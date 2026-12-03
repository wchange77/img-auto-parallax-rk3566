#!/usr/bin/env node
// Batch depth maps: photos/*.jpg -> <out>/*.depth.png
//
//   node tools/batch_depth.mjs                      # Depth Anything V2 Small, 518 long side
//   node tools/batch_depth.mjs 518 256              # explicit long side + gray levels
//   node tools/batch_depth.mjs --model zip          # ZipDepth base (448x256, unit norm)
//   node tools/batch_depth.mjs --model zip --out gallery/depths-zip
//
// Both models write the same format: 8-bit gray, near = bright, N levels, model output size.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { basename, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import * as ort from 'onnxruntime-node'
import jpeg from 'jpeg-js'
import { PNG } from 'pngjs'

const ROOT = fileURLToPath(new URL('..', import.meta.url))

const MODELS = {
  // Depth Anything V2 Small, aspect-following input on a multiple of 14
  da: {
    file: join(ROOT, 'models/depth-anything-v2-small-q4f16.onnx'),
    input: 'pixel_values',
    output: 'predicted_depth',
    norm: 'imagenet',
    multiple: 14,
    longSide: 518,
  },
  // ZipDepth npu variant (unfold-free upsampling, the one the 2d3d SDK ships)
  'zip-npu': {
    file: join(ROOT, 'models/zipdepth_448x256_embed.onnx'),
    input: 'image',
    output: 'depth',
    norm: 'unit',
    fixed: [448, 256],
    longSide: 448,
  },
  // ZipDepth base with the convex/unfold head ("best accuracy" per its README)
  'zip-unfold': {
    file: join(ROOT, 'models/zipdepth_unfold_512x288_embed.onnx'),
    input: 'image',
    output: 'depth',
    norm: 'unit',
    fixed: [512, 288],
    longSide: 512,
  },
  // ZipDepth base (ECCV 2026, 6.1M params, distilled from Depth Anything V2 Large)
  zip: {
    file: join(ROOT, 'models/zipdepth_448x256_embed.onnx'),
    input: 'image',
    output: 'depth',
    norm: 'unit',
    fixed: [448, 256], // W, H
    longSide: 448,
  },
}

const argv = process.argv.slice(2)
const flag = (name, dflt) => {
  const i = argv.indexOf(`--${name}`)
  return i >= 0 ? argv[i + 1] : dflt
}
const positional = argv.filter((a, i) => !a.startsWith('--') && !(i > 0 && argv[i - 1].startsWith('--')))
const modelKey = flag('model', 'da')
const model = MODELS[modelKey]
if (!model)
  throw new Error(`unknown --model ${modelKey}, expected ${Object.keys(MODELS).join('|')}`)

const RES = Number(flag('resolution', positional[0] ?? model.longSide))
const LEVELS = Number(flag('levels', positional[1] ?? 256))
const OUT_DIR = flag('out', join(ROOT, modelKey === 'da' ? 'gallery/depths' : `gallery/depths-${modelKey}`))
const PHOTOS = flag('photos', join(ROOT, 'gallery/photos'))
const mean = [0.485, 0.456, 0.406]
const std = [0.229, 0.224, 0.225]

mkdirSync(OUT_DIR, { recursive: true })

function resize(src, sw, sh, dw, dh) {
  const out = new Uint8ClampedArray(dw * dh * 4)
  const xr = sw / dw
  const yr = sh / dh
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, Math.max(0, (y + 0.5) * yr - 0.5))
    const y0 = Math.floor(sy); const y1 = Math.min(sh - 1, y0 + 1); const wy = sy - y0
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.max(0, (x + 0.5) * xr - 0.5))
      const x0 = Math.floor(sx); const x1 = Math.min(sw - 1, x0 + 1); const wx = sx - x0
      const o = (y * dw + x) * 4
      for (let c = 0; c < 3; c++) {
        const p00 = src[(y0 * sw + x0) * 4 + c]
        const p10 = src[(y0 * sw + x1) * 4 + c]
        const p01 = src[(y1 * sw + x0) * 4 + c]
        const p11 = src[(y1 * sw + x1) * 4 + c]
        out[o + c] = (p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy
      }
      out[o + 3] = 255
    }
  }
  return out
}

function inputSize(w, h) {
  if (model.fixed)
    return model.fixed
  const scale = RES / Math.max(w, h)
  const snap = v => Math.max(model.multiple, Math.round((v * scale) / model.multiple) * model.multiple)
  return [snap(w), snap(h)]
}

const session = await ort.InferenceSession.create(model.file, {
  executionProviders: ['cpu'],
  graphOptimizationLevel: 'all',
})
const files = readdirSync(PHOTOS).filter(f => /\.jpe?g$/i.test(f)).sort()
let done = 0
const t0 = performance.now()

for (const f of files) {
  const out = join(OUT_DIR, basename(f, extname(f)) + '.depth.png')
  const img = jpeg.decode(readFileSync(join(PHOTOS, f)), { useTArray: true, formatAsRGBA: true })
  const [W, H] = inputSize(img.width, img.height)
  const rgba = resize(img.data, img.width, img.height, W, H)
  const px = W * H
  const nchw = new Float32Array(px * 3)
  for (let c = 0; c < 3; c++) {
    const m = model.norm === 'imagenet' ? mean[c] : 0
    const s = model.norm === 'imagenet' ? std[c] : 1
    for (let i = 0; i < px; i++)
      nchw[c * px + i] = (rgba[i * 4 + c] / 255 - m) / s
  }
  const t = await session.run({ [model.input]: new ort.Tensor('float32', nchw, [1, 3, H, W]) })
  const raw = t[model.output].data
  const dims = t[model.output].dims
  const ow = dims[dims.length - 1]
  const oh = dims[dims.length - 2]
  let lo = Infinity; let hi = -Infinity
  for (let i = 0; i < raw.length; i++) { const v = raw[i]; if (v < lo) lo = v; if (v > hi) hi = v }
  const span = hi - lo
  const steps = Math.max(1, LEVELS - 1)
  const png = new PNG({ width: ow, height: oh, colorType: 0, inputColorType: 6 })
  const buf = Buffer.alloc(ow * oh * 4)
  for (let i = 0; i < ow * oh; i++) {
    const nx = span > 0 ? Math.min(1, Math.max(0, (raw[i] - lo) / span)) : 0
    const v = Math.round(Math.round(nx * steps) * 255 / steps)
    buf[i * 4] = v; buf[i * 4 + 1] = v; buf[i * 4 + 2] = v; buf[i * 4 + 3] = 255
  }
  png.data = buf
  writeFileSync(out, PNG.sync.write(png, { colorType: 0, inputColorType: 6, deflateLevel: 9 }))
  done++
  process.stdout.write(`[${done}/${files.length}] ${f} ${img.width}x${img.height} -> ${ow}x${oh} raw[${lo.toFixed(2)},${hi.toFixed(2)}]\n`)
}
console.log(`${modelKey}: ${done} maps in ${((performance.now() - t0) / 1000).toFixed(1)}s -> ${OUT_DIR}`)
