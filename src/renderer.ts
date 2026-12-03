import type { Buffer, Compute, Effect, Gpu, Surface, Target, Texture } from 'vgpu'
import type { DepthData } from './depth-processor'
import type { FitTransform } from './fit'
import type { ParallaxLayer } from './types'
import { compute, effect, frame, sampler, texture } from 'vgpu'
import { sourceSize } from './preprocess'
import fillBackgroundWgsl from './shaders/fill-background.wgsl'
import focusWgsl from './shaders/focus.wgsl'
import parallaxWgsl from './shaders/parallax.wgsl'

export const LAYER_INDEX: Readonly<Record<ParallaxLayer, 0 | 1 | 2 | 3>> = {
  image: 0,
  foreground: 1,
  flat: 2,
  background: 3,
}

const IDENTITY_FIT: FitTransform = {
  scale: [1, 1],
  offset: [0, 0],
}

/** Raw CPU RGBA8 pixel buffer paired with its `[width, height]`. */
export interface RgbaSource {
  readonly rgba: Uint8ClampedArray
  readonly size: readonly [number, number]
}

/** Anything {@link ParallaxRenderer.setColour} can upload or bind as the colour layer. */
export type ColourSource = Texture | RgbaSource | GPUCopyExternalImageSource

export interface ColourUploadOptions {
  /** Override the destination `[width, height]` when copying an external image source. */
  readonly size?: readonly [number, number]
  readonly flipY?: boolean
  readonly premultipliedAlpha?: boolean
}

export interface ParallaxDrawParams {
  /** Pointer position over the box, -1..1 on each axis. */
  readonly pointer: readonly [number, number]
  /** Maximum displacement, as a fraction of the image height. */
  readonly strength: number
  /** Nearness (0 far .. 1 near) of the plane that stays still. */
  readonly focus: number
  /** Show the nearness map instead of the colour image (default `false`). */
  readonly depthView?: boolean
  /** Depth-of-field blur amount, 0..1 (default `0`). */
  readonly blur?: number
  /** Where depth of field focuses, 0..1 over the box (defaults to `pointer` mapped to 0..1). */
  readonly focusPoint?: readonly [number, number]
  /** 0 focuses at `focus`, 1 at the depth under `focusPoint` (default `0`). */
  readonly follow?: number
  /** Seconds since the previous frame, for easing focus pull (default `1 / 60`). */
  readonly dt?: number
  /** How the colour source maps into the output box (default identity). */
  readonly fit?: FitTransform
  /** Layer mode: `'image'`/`0`, `'foreground'`/`1`, `'flat'`/`2`, or `'background'`/`3` (default `0`). */
  readonly layer?: ParallaxLayer | 0 | 1 | 2 | 3
  /** Nearness threshold between foreground and background layers, 0..1 (default `0.6`). */
  readonly cutoff?: number
}

/**
 * Pure parallax renderer: manages the colour texture (CPU bytes, direct GPU
 * `copyExternalImageToTexture` from video/canvas/DOM, or a caller-owned `Texture`),
 * focus-pull state, lazy background fill, and the parallax fragment pass.
 */
export interface ParallaxRenderer {
  readonly colour: Texture
  readonly colourSize: readonly [number, number]
  /**
   * Ensure an owned `rgba8unorm` texture of `size` (with `render_attachment`, `copy_dst`,
   * and `texture_binding` usage), mark it active, and return it. Useful for direct GPU writes
   * such as HTML-in-Canvas `queue.drawElementImageToTexture`.
   */
  ensureColourTexture: (size: readonly [number, number]) => Texture
  /** Upload or bind a colour source (zero CPU readback for `HTMLVideoElement` / `VideoFrame` / canvases / `Texture`). */
  setColour: (source: ColourSource, options?: ColourUploadOptions) => Texture
  /** Mark cached background-fill data stale (call after mutating an external `Texture` in place). */
  invalidateFill: () => void
  /** Snap depth-of-field focus on the next draw instead of easing from the previous scene. */
  snapFocus: () => void
  draw: (output: Surface | Target, depth: DepthData, params: ParallaxDrawParams) => void
  dispose: () => void
}

/** Time constant of the focus pull, in seconds. */
const FOCUS_PULL = 0.18

function bytes(view: Uint8ClampedArray): Uint8Array<ArrayBuffer> {
  return new Uint8Array(view.buffer as ArrayBuffer, view.byteOffset, view.byteLength)
}

function isTexture(source: ColourSource): source is Texture {
  return typeof source === 'object' && source !== null && 'gpu' in source && 'view' in source && 'size' in source
}

function isRgbaSource(source: ColourSource): source is RgbaSource {
  return typeof source === 'object' && source !== null && 'rgba' in source && 'size' in source
}

function resolveLayer(layer: ParallaxDrawParams['layer']): 0 | 1 | 2 | 3 {
  if (layer === undefined)
    return 0
  return typeof layer === 'number'
    ? layer
    : LAYER_INDEX[layer]
}

export function createParallaxRenderer(gpu: Gpu, label = 'img-auto-parallax'): ParallaxRenderer {
  const view: Effect = effect(gpu, parallaxWgsl, { label: `${label}-view` })
  const focuser: Compute = compute(gpu, focusWgsl, { label: `${label}-focus` })
  const bilinear = sampler(gpu, { magFilter: 'linear', minFilter: 'linear' })

  const storage = (size: number, name: string): Buffer => gpu.device.createBuffer({
    size: Math.max(4, size),
    usage: ['storage', 'copy_dst'],
    label: `${label}-${name}`,
  })

  const focusState = storage(4, 'focus')
  let snapFocusNext = true

  const makeColourTexture = (size: readonly [number, number], name: string, storageBinding = false): Texture => texture(gpu, {
    kind: '2d',
    size: [size[0], size[1]],
    format: 'rgba8unorm',
    usage: storageBinding
      ? ['texture_binding', 'storage_binding']
      // `render_attachment` is required by WebGPU for `copyExternalImageToTexture` / `drawElementImageToTexture`.
      : ['texture_binding', 'copy_dst', 'render_attachment'],
    label: `${label}-${name}`,
  })

  let ownedColour = makeColourTexture([1, 1], 'colour')
  let activeColour: Texture = ownedColour
  let colourSize: [number, number] = [1, 1]
  let colourVersion = 0

  /** Background fill pyramid (`layer: 3` only), allocated on first use. */
  let filler: Compute | undefined
  let pyramid: Buffer | undefined
  let pyramidBytes = 0
  let filled: Texture | undefined
  let filledKey: string | undefined

  function ensureColourTexture(size: readonly [number, number]): Texture {
    const w = Math.max(1, Math.round(size[0]))
    const h = Math.max(1, Math.round(size[1]))
    if (ownedColour.size[0] !== w || ownedColour.size[1] !== h) {
      ownedColour.destroy()
      ownedColour = makeColourTexture([w, h], 'colour')
    }
    activeColour = ownedColour
    colourSize = [w, h]
    colourVersion += 1
    filledKey = undefined
    return ownedColour
  }

  /** Fill the background behind everything nearer than `cutoff` (see fill-background.wgsl). */
  function fill(depth: DepthData, cutoff: number): void {
    filler ??= compute(gpu, fillBackgroundWgsl, { label: `${label}-fill` })
    const levels: { size: [number, number], offset: number }[] = []
    let size: [number, number] = [colourSize[0], colourSize[1]]
    let offset = 0
    for (;;) {
      levels.push({ size, offset })
      offset += size[0] * size[1]
      if (size[0] === 1 && size[1] === 1)
        break
      size = [
        Math.max(1, Math.ceil(size[0] / 2)),
        Math.max(1, Math.ceil(size[1] / 2)),
      ]
    }
    if (pyramidBytes !== offset * 4) {
      pyramid?.dispose()
      pyramid = storage(offset * 4, 'fill')
      pyramidBytes = offset * 4
    }
    if (filled?.size[0] !== colourSize[0] || filled.size[1] !== colourSize[1]) {
      filled?.destroy()
      filled = makeColourTexture(colourSize, 'filled', true)
    }
    const run = (mode: number, write: typeof levels[number], read: typeof levels[number]): void => {
      filler!.set({
        uniforms: {
          size: write.size,
          other_size: read.size,
          offset: write.offset,
          other_offset: read.offset,
          mode,
          grow: Math.max(1, Math.round(Math.max(colourSize[0], colourSize[1]) / 512)),
          cutoff,
        },
        nearness: depth.buffer,
        colour: activeColour,
        pyramid: pyramid!,
        filled: filled!,
      })
      filler!.dispatch(Math.ceil(write.size[0] / 8), Math.ceil(write.size[1] / 8))
    }
    run(0, levels[0]!, levels[0]!)
    for (let k = 0; k + 1 < levels.length; k++)
      run(1, levels[k + 1]!, levels[k]!)
    for (let k = levels.length - 2; k >= 0; k--)
      run(2, levels[k]!, levels[k + 1]!)
    filledKey = `${colourVersion}:${depth.version}:${cutoff}`
  }

  return {
    get colour() {
      return activeColour
    },
    get colourSize() {
      return colourSize
    },

    ensureColourTexture,

    setColour(source, options) {
      if (isTexture(source)) {
        activeColour = source
        colourSize = [source.size[0], source.size[1] ?? 1]
        colourVersion += 1
        filledKey = undefined
        return source
      }
      if (isRgbaSource(source)) {
        const tex = ensureColourTexture(source.size)
        gpu.device.queue.gpu.writeTexture(
          { texture: tex.gpu },
          bytes(source.rgba),
          { bytesPerRow: colourSize[0] * 4 },
          colourSize,
        )
        return tex
      }
      const [w, h] = options?.size ?? sourceSize(source as CanvasImageSource)
      if (!(w > 0 && h > 0))
        throw new Error(`[img-auto-parallax] colour source has no intrinsic size (${w}x${h}).`)
      const tex = ensureColourTexture([w, h])
      gpu.device.queue.gpu.copyExternalImageToTexture(
        { source, flipY: options?.flipY ?? false },
        { texture: tex.gpu, premultipliedAlpha: options?.premultipliedAlpha ?? false },
        colourSize,
      )
      return tex
    },

    invalidateFill() {
      colourVersion += 1
      filledKey = undefined
    },

    snapFocus() {
      snapFocusNext = true
    },

    draw(output, depth, params) {
      const fit = params.fit ?? IDENTITY_FIT
      const blur = params.blur ?? 0
      const follow = params.follow ?? 0
      const dt = params.dt ?? (1 / 60)
      const layer = resolveLayer(params.layer)
      const cutoff = params.cutoff ?? 0.6
      const focusPoint = params.focusPoint ?? [
        params.pointer[0] * 0.5 + 0.5,
        params.pointer[1] * 0.5 + 0.5,
      ]

      if (depth.hasDepth && blur > 0) {
        focuser.set({
          uniforms: {
            point: [
              focusPoint[0] * fit.scale[0] + fit.offset[0],
              focusPoint[1] * fit.scale[1] + fit.offset[1],
            ],
            follow,
            focus: params.focus,
            ease: snapFocusNext
              ? 1
              : 1 - Math.exp(-dt / FOCUS_PULL),
            depth_size: depth.size,
          },
          nearness: depth.buffer,
          focus_state: focusState,
        })
        focuser.dispatch(1)
        snapFocusNext = false
      }
      else if (blur <= 0) {
        snapFocusNext = true
      }
      const nextFillKey = `${colourVersion}:${depth.version}:${cutoff}`
      if (depth.hasDepth && layer === 3 && filledKey !== nextFillKey)
        fill(depth, cutoff)

      view.set({
        uniforms: {
          resolution: output.size,
          depth_size: depth.size,
          colour_size: colourSize,
          pointer: params.pointer,
          strength: params.strength,
          focus: params.focus,
          has_result: depth.hasDepth ? 1 : 0,
          view: params.depthView ? 1 : 0,
          blur,
          fit_scale: fit.scale,
          fit_offset: fit.offset,
          layer,
          cutoff,
        },
        nearness: depth.texture,
        colour: activeColour,
        focus_state: focusState,
        filled: layer === 3 && filled
          ? filled
          : activeColour,
        bilinear,
      })
      frame(gpu, current => current.pass({ target: output }, pass => pass.draw(view)))
    },

    dispose() {
      view.dispose()
      focuser.dispose()
      filler?.dispose()
      pyramid?.dispose()
      filled?.destroy()
      focusState.dispose()
      ownedColour.destroy()
    },
  }
}
