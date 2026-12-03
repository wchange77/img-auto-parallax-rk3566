import type { Buffer, Compute, Effect, Gpu, Target, Texture } from 'vgpu'
import type { DepthModelSpec } from './models'
import { compute, effect, frame, target } from 'vgpu'
import { readNearnessImage } from './preprocess'
import closeDepthWgsl from './shaders/close-depth.wgsl'
import nearnessTextureWgsl from './shaders/nearness-texture.wgsl'
import normalizeDepthWgsl from './shaders/normalize-depth.wgsl'
import reduceRangeWgsl from './shaders/reduce-range.wgsl'
import sharpenDepthWgsl from './shaders/sharpen-depth.wgsl'
import upsampleDepthWgsl from './shaders/upsample-depth.wgsl'

/** Controls post-processing applied to a depth/nearness map on the GPU. */
export interface DepthRefineOptions {
  /**
   * Run colour-guided joint bilateral upsampling and occlusion-edge sharpening (default `true`).
   * Pass `false` for exact synthetic depth maps (e.g. DOM-in-Canvas z-depth) or when you want
   * the raw map as-is with minimal GPU cost.
   */
  readonly refine?: boolean
  /**
   * Override morphological closing + occlusion-edge sharpening independently of `refine`.
   * Defaults to `refine ?? true`.
   */
  readonly sharpen?: boolean
}

/** Processed GPU nearness state consumed by {@link ParallaxRenderer}. */
export interface DepthData {
  readonly hasDepth: boolean
  readonly size: readonly [number, number]
  /** Monotonic counter incremented on every depth update (for cache invalidation). */
  readonly version: number
  /** Final 0..1 nearness storage buffer (`f32`, row-major). */
  readonly buffer: Buffer
  /** Filterable `r16float` texture mirror of `buffer`, sampled by the parallax shader. */
  readonly texture: Target
}

/**
 * Turns raw model outputs, normalized nearness arrays, or grayscale depth images into
 * a GPU-ready nearness map (`r16float` texture + `f32` storage buffer).
 */
export interface DepthProcessor extends DepthData {
  /** Normalize a GPU-resident model output buffer and optionally refine it against `guide`. */
  fromModelBuffer: (
    depth: Buffer,
    model: DepthModelSpec,
    depthSize: readonly [number, number],
    guide?: Texture,
    options?: DepthRefineOptions,
  ) => void
  /** Upload a 0..1 nearness array (1 = near) and optionally refine it against `guide`. */
  fromNearness: (
    nearness: Float32Array,
    depthSize: readonly [number, number],
    guide?: Texture,
    options?: DepthRefineOptions,
  ) => void
  /** Decode a grayscale depth image/canvas (red channel, near = bright) and upload it. */
  fromImage: (
    depthMap: CanvasImageSource,
    guide?: Texture,
    options?: DepthRefineOptions,
  ) => void
  dispose: () => void
}

/** An offscreen target's textures, released ahead of the device (`Target` does not type `destroy`). */
function destroyTarget(t: Target): void {
  (t as Target & { destroy?: () => void }).destroy?.()
}

function bytes(view: Float32Array | Uint32Array): Uint8Array<ArrayBuffer> {
  return new Uint8Array(view.buffer as ArrayBuffer, view.byteOffset, view.byteLength)
}

export function createDepthProcessor(gpu: Gpu, label = 'img-auto-parallax-depth'): DepthProcessor {
  const reducer: Compute = compute(gpu, reduceRangeWgsl, { label: `${label}-range` })
  const normalizer: Compute = compute(gpu, normalizeDepthWgsl, { label: `${label}-normalize` })
  const upsampler: Compute = compute(gpu, upsampleDepthWgsl, { label: `${label}-upsample` })
  const dilater: Compute = compute(gpu, closeDepthWgsl, { label: `${label}-dilate` })
  const eroder: Compute = compute(gpu, closeDepthWgsl, { label: `${label}-erode` })
  const sharpener: Compute = compute(gpu, sharpenDepthWgsl, { label: `${label}-sharpen` })
  const toTexture: Effect = effect(gpu, nearnessTextureWgsl, { label: `${label}-texture` })

  const storage = (size: number, name: string): Buffer => gpu.device.createBuffer({
    size: Math.max(4, size),
    usage: ['storage', 'copy_dst'],
    label: `${label}-${name}`,
  })

  const range = storage(8, 'range')
  let lowNearness = storage(4, 'nearness-low')
  let lowBytes = 4
  let fullNearness = storage(4, 'nearness-full')
  let nearness = storage(4, 'nearness')
  let nearnessBytes = 4
  let depthSize: [number, number] = [1, 1]
  let hasDepth = false
  let version = 0

  const nearnessTexture: Target = target(gpu, {
    size: [1, 1],
    format: 'r16float',
    label: `${label}-nearness-texture`,
  })

  function resize(buffer: Buffer, currentBytes: number, needed: number, name: string): Buffer {
    if (currentBytes === needed)
      return buffer
    buffer.dispose()
    return storage(needed, name)
  }

  function ensureLow(size: readonly [number, number]): void {
    const needed = size[0] * size[1] * 4
    lowNearness = resize(lowNearness, lowBytes, needed, 'nearness-low')
    lowBytes = needed
  }

  function ensureNearness(size: readonly [number, number]): void {
    const needed = size[0] * size[1] * 4
    if (nearnessBytes !== needed) {
      fullNearness = resize(fullNearness, nearnessBytes, needed, 'nearness-full')
      nearness = resize(nearness, nearnessBytes, needed, 'nearness')
    }
    nearnessBytes = needed
    depthSize = [size[0], size[1]]
  }

  function updateTexture(): void {
    if (nearnessTexture.size[0] !== depthSize[0] || nearnessTexture.size[1] !== depthSize[1])
      nearnessTexture.resize(depthSize)
    toTexture.set({
      uniforms: { size: depthSize },
      nearness,
    })
    frame(gpu, current => current.pass({ target: nearnessTexture }, pass => pass.draw(toTexture)))
    hasDepth = true
    version += 1
  }

  /** Close (`fullNearness` → `nearness` → `fullNearness`), then snap edges into `nearness`. */
  function sharpenFull(): void {
    const groups = [
      Math.ceil(depthSize[0] / 8),
      Math.ceil(depthSize[1] / 8),
    ] as const
    // About 1 px per 512 px of the long side: wide enough for the slivers a depth
    // model leaves along thin edges, narrow enough to keep real gaps open.
    const radius = Math.max(1, Math.round(Math.max(depthSize[0], depthSize[1]) / 512))
    dilater.set({
      uniforms: { size: depthSize, radius, mode: 0 },
      source: fullNearness,
      closed: nearness,
    })
    dilater.dispatch(groups[0], groups[1])
    eroder.set({
      uniforms: { size: depthSize, radius, mode: 1 },
      source: nearness,
      closed: fullNearness,
    })
    eroder.dispatch(groups[0], groups[1])
    sharpener.set({
      // About 1 px per 768 px of the long side, at most the edge window (4 px).
      uniforms: {
        size: depthSize,
        grow: Math.min(4, Math.max(1, Math.round(Math.max(depthSize[0], depthSize[1]) / 768))),
      },
      nearness: fullNearness,
      sharpened: nearness,
    })
    sharpener.dispatch(groups[0], groups[1])
    updateTexture()
  }

  /** Low-res nearness → guide colour resolution, edges following the colour texture. */
  function upsample(low: readonly [number, number], guide: Texture, sharpen: boolean): void {
    const high: [number, number] = [guide.size[0], guide.size[1] ?? 1]
    ensureNearness(high)
    upsampler.set({
      uniforms: { low_size: low, high_size: high },
      low: lowNearness,
      colour: guide,
      high: sharpen ? fullNearness : nearness,
    })
    upsampler.dispatch(Math.ceil(high[0] / 8), Math.ceil(high[1] / 8))
    if (sharpen)
      sharpenFull()
    else
      updateTexture()
  }

  return {
    get hasDepth() {
      return hasDepth
    },
    get size() {
      return depthSize
    },
    get version() {
      return version
    },
    get buffer() {
      return nearness
    },
    get texture() {
      return nearnessTexture
    },

    fromModelBuffer(depth, model, size, guide, options) {
      const refine = options?.refine ?? true
      const sharpen = options?.sharpen ?? refine
      const shouldUpsample = refine && !!guide && (guide.size[0] !== size[0] || guide.size[1] !== size[1])
      const count = size[0] * size[1]

      let targetBuffer: Buffer
      if (shouldUpsample) {
        ensureLow(size)
        targetBuffer = lowNearness
      }
      else {
        ensureNearness(size)
        targetBuffer = sharpen ? fullNearness : nearness
      }

      range.write(bytes(new Uint32Array([0xFFFFFFFF, 0])))
      reducer.set({
        uniforms: { count },
        depth,
        range,
      })
      reducer.dispatch(1)
      const metric = model.output.kind === 'metric'
        ? model.output
        : undefined
      normalizer.set({
        uniforms: {
          count,
          mode: metric ? 0 : 1,
          near_meters: metric?.near ?? 0.35,
          far_meters: metric?.far ?? 10,
        },
        depth,
        range,
        nearness: targetBuffer,
      })
      normalizer.dispatch(Math.ceil(count / 64))

      if (shouldUpsample)
        upsample(size, guide!, sharpen)
      else if (sharpen)
        sharpenFull()
      else
        updateTexture()
    },

    fromNearness(data, size, guide, options) {
      const refine = options?.refine ?? true
      const sharpen = options?.sharpen ?? refine
      const shouldUpsample = refine && !!guide && (guide.size[0] !== size[0] || guide.size[1] !== size[1])

      if (shouldUpsample) {
        ensureLow(size)
        lowNearness.write(bytes(data))
        upsample(size, guide!, sharpen)
        return
      }
      ensureNearness(size)
      if (sharpen) {
        fullNearness.write(bytes(data))
        sharpenFull()
      }
      else {
        nearness.write(bytes(data))
        updateTexture()
      }
    },

    fromImage(depthMap, guide, options) {
      const { nearness: data, depthSize: size } = readNearnessImage(depthMap)
      this.fromNearness(data, size, guide, options)
    },

    dispose() {
      for (const kernel of [
        reducer,
        normalizer,
        upsampler,
        dilater,
        eroder,
        sharpener,
        toTexture,
      ])
        kernel.dispose()
      destroyTarget(nearnessTexture)
      range.dispose()
      lowNearness.dispose()
      fullNearness.dispose()
      nearness.dispose()
    },
  }
}
