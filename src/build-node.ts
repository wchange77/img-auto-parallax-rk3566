/**
 * Node.js API: generate depth maps ahead of time, so pages can use
 * `<img-auto-parallax src-depth>` and never load a model in the browser.
 */
import type { DepthModelOption, DepthModelSpec } from '../../img-auto-parallax/src/internal'
import { Buffer } from 'node:buffer'
import { createHash } from 'node:crypto'
import { glob, mkdir, readFile, stat, writeFile } from 'node:fs/promises'
import { availableParallelism } from 'node:os'
import { dirname, extname, isAbsolute, join, relative, resolve } from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'
import jpeg from 'jpeg-js'
import { PNG } from 'pngjs'
import { DEFAULT_MODEL, depthMapPath, fitWithin, inferenceSize, jointBilateralUpsample, MAX_COLOUR_SIDE, nearnessToRgba, normalizeDepth, resizeRgba, resolveModel, rgbaToNchw } from '../../img-auto-parallax/src/internal'
import { orientJpeg } from './jpeg-orientation'

export { depthMapPath } from '../../img-auto-parallax/src/internal'

export interface DepthMapOptions {
  /** Model to use (default `depth-anything`). Must match what looks right for your photos. */
  model?: DepthModelOption
  /**
   * Long side of the model input in px (default 518, what Depth Anything is
   * trained at), or `'full'` for the image's own size up to 2048 px. `'full'` is
   * ~60× slower, needs gigabytes of memory, and usually comes out softer. Ignored
   * by fixed-size models. See `mapSize` for the size of the written map.
   */
  resolution?: number | 'full'
  /**
   * Size of the written map. `'model'` (default) keeps the model's own output size: the
   * browser upsamples it along the photo's edges just as it does live, so it looks the
   * same at a fraction of the bytes. `'full'` writes it already upsampled, 1:1 with the
   * photo (up to 2048 px, several times larger), e.g. to inspect or retouch it by hand.
   */
  mapSize?: 'model' | 'full'
  /**
   * Gray levels in the written map (2–256, default 128). Fewer compress better; the
   * browser's edge-aware upsampling smooths the steps, and 128 keeps them below what
   * the parallax shows. 256 keeps full 8-bit precision.
   */
  levels?: number
}

export interface DepthMap {
  width: number
  height: number
  /** Grayscale PNG, near = bright. */
  png: Uint8Array
}

interface DecodedImage {
  width: number
  height: number
  data: Uint8Array
}

type Ort = typeof import('onnxruntime-web')
type Session = import('onnxruntime-web').InferenceSession

let ort: Promise<Ort> | undefined
const sessions = new Map<string, Promise<Session>>()

/** Decode a JPEG or PNG to RGBA. */
export function decodeImage(bytes: Uint8Array): DecodedImage {
  if (bytes[0] === 0xFF && bytes[1] === 0xD8) {
    const image = jpeg.decode(bytes, { useTArray: true, formatAsRGBA: true, maxMemoryUsageInMB: 1024 })
    return orientJpeg(image)
  }
  if (bytes[0] === 0x89 && bytes[1] === 0x50) {
    const image = PNG.sync.read(Buffer.from(bytes))
    return { width: image.width, height: image.height, data: image.data }
  }
  throw new Error('[img-auto-parallax] only JPEG and PNG images can be precompiled.')
}

function encodePng(rgba: Uint8ClampedArray, width: number, height: number): Uint8Array {
  const png = new PNG({
    width,
    height,
    colorType: 0,
    inputColorType: 6,
  })
  png.data = Buffer.from(rgba.buffer, rgba.byteOffset, rgba.byteLength)
  // Maximum deflate: written once, downloaded on every visit.
  return new Uint8Array(PNG.sync.write(png, { colorType: 0, inputColorType: 6, deflateLevel: 9 }))
}

async function loadModelBytes(model: DepthModelSpec): Promise<Uint8Array> {
  const url = typeof model.url === 'string'
    ? new URL(model.url)
    : model.url
  if (url.protocol === 'file:')
    return new Uint8Array(await readFile(fileURLToPath(url)))
  const response = await fetch(url)
  if (!response.ok)
    throw new Error(`[img-auto-parallax] could not download ${url} (HTTP ${response.status}).`)
  return new Uint8Array(await response.arrayBuffer())
}

function getSession(model: DepthModelSpec): Promise<Session> {
  const key = String(model.url)
  let session = sessions.get(key)
  if (!session) {
    session = (async () => {
      ort ??= import('onnxruntime-web').then((mod) => {
        mod.env.wasm.numThreads = Math.min(4, availableParallelism())
        return mod
      })
      const runtime = await ort
      return runtime.InferenceSession.create(await loadModelBytes(model), {
        executionProviders: ['wasm'],
      })
    })()
    sessions.set(key, session)
    session.catch(() => sessions.delete(key))
  }
  return session
}

/** Run the depth model on an image (JPEG/PNG bytes) on the CPU, and encode the depth map. */
export async function generateDepthMap(image: Uint8Array, options: DepthMapOptions = {}): Promise<DepthMap> {
  // CPU inference runs fp16 weights fine, so always use the bundled build.
  const model = resolveModel(options.model ?? DEFAULT_MODEL, true)
  const decoded = decodeImage(image)
  const resolution = options.resolution === 'full'
    ? Math.max(...fitWithin(decoded.width, decoded.height, MAX_COLOUR_SIDE))
    : options.resolution ?? 518
  const [width, height] = inferenceSize(model, decoded.width, decoded.height, resolution)
  const rgba = resizeRgba(decoded.data, decoded.width, decoded.height, width, height)
  const session = await getSession(model)
  const runtime = await ort!
  const input = new runtime.Tensor('float32', rgbaToNchw(rgba, width, height, model.normalization), [1, 3, height, width])
  const outputs = await session.run({ [model.inputName]: input })
  const output = outputs[model.outputName]
  if (!output || output.type !== 'float32')
    throw new Error(`[img-auto-parallax] model output "${model.outputName}" is missing or not float32.`)
  const dims = output.dims
  const outW = dims.at(-1)!
  const outH = dims.at(-2)!
  const nearness = normalizeDepth(output.data as Float32Array, model.output)
  const levels = options.levels ?? 128
  if (options.mapSize !== 'full') {
    return {
      width: outW,
      height: outH,
      png: encodePng(nearnessToRgba(nearness, levels), outW, outH),
    }
  }
  // 1:1 with the image (as displayed, up to the browser's colour cap), with depth
  // edges snapped to the photo's edges, exactly as the GPU does live.
  const [width1, height1] = fitWithin(decoded.width, decoded.height, MAX_COLOUR_SIDE)
  const guide = width1 === decoded.width && height1 === decoded.height
    ? decoded.data
    : resizeRgba(decoded.data, decoded.width, decoded.height, width1, height1)
  const full = jointBilateralUpsample(nearness, outW, outH, guide, width1, height1)
  return {
    width: width1,
    height: height1,
    png: encodePng(nearnessToRgba(full, levels), width1, height1),
  }
}

export interface PrecomputeOptions extends DepthMapOptions {
  /** Base directory for relative patterns (default `process.cwd()`). */
  cwd?: string
  /** Output suffix replacing the extension (default `.depth.png`). */
  suffix?: string
  /** Regenerate even when the depth map is up to date. */
  force?: boolean
  /** Where to keep the cache manifest (default `node_modules/.cache/img-auto-parallax.json` under `cwd`). */
  cacheFile?: string
  onProgress?: (event: { file: string, output: string, status: 'generated' | 'cached', index: number, total: number }) => void
}

export interface PrecomputeResult {
  generated: string[]
  cached: string[]
}

/**
 * Generate `photo.depth.png` next to every matching image. Unchanged images
 * (same content, model and resolution) are skipped.
 */
export async function precompute(patterns: string | string[], options: PrecomputeOptions = {}): Promise<PrecomputeResult> {
  const cwd = resolve(options.cwd ?? process.cwd())
  const suffix = options.suffix ?? '.depth.png'
  const sourcesByOutput = new Map<string, string>()
  for (const pattern of Array.isArray(patterns)
    ? patterns
    : [patterns]) {
    for await (const file of glob(pattern, { cwd })) {
      const absolute = isAbsolute(file)
        ? file
        : join(cwd, file)
      if (absolute.endsWith(suffix) || !/\.(?:jpe?g|png)$/i.test(extname(absolute)))
        continue
      const output = depthMapPath(absolute, suffix)
      const previous = sourcesByOutput.get(output)
      if (previous && previous !== absolute) {
        throw new Error(`[img-auto-parallax] "${relative(cwd, previous)}" and "${relative(cwd, absolute)}" both generate "${relative(cwd, output)}". Rename one image or use separate directories.`)
      }
      sourcesByOutput.set(output, absolute)
    }
  }
  const files = [
    ...sourcesByOutput.values(),
  ].sort()

  const cacheFile = options.cacheFile ?? join(cwd, 'node_modules/.cache/img-auto-parallax.json')
  let cache: Record<string, string> = {}
  try {
    cache = JSON.parse(await readFile(cacheFile, 'utf8'))
  }
  catch {}
  const modelKey = String(resolveModel(options.model ?? DEFAULT_MODEL, true).url).split('/').pop()
  // Bump the format version when the map algorithm changes, so caches regenerate.
  const settingsKey = `v3:${modelKey}:${options.resolution ?? 518}:${options.mapSize ?? 'model'}:${options.levels ?? 128}`

  const result: PrecomputeResult = { generated: [], cached: [] }
  for (const [index, file] of files.entries()) {
    const output = depthMapPath(file, suffix)
    const bytes = new Uint8Array(await readFile(file))
    const hash = `${settingsKey}:${createHash('sha256').update(bytes).digest('hex').slice(0, 16)}`
    const key = relative(cwd, file)
    const exists = await stat(output).then(() => true, () => false)
    if (!options.force && exists && cache[key] === hash) {
      result.cached.push(output)
      options.onProgress?.({
        file,
        output,
        status: 'cached',
        index,
        total: files.length,
      })
      continue
    }
    const map = await generateDepthMap(bytes, options)
    await writeFile(output, map.png)
    cache[key] = hash
    result.generated.push(output)
    options.onProgress?.({
      file,
      output,
      status: 'generated',
      index,
      total: files.length,
    })
  }
  await mkdir(dirname(cacheFile), { recursive: true })
  await writeFile(cacheFile, `${JSON.stringify(cache, null, 2)}\n`)
  return result
}
