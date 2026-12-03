import type { DepthModelSpec } from './models'
import type { StoredDepthMap } from './storage'
import { rgbaToNearness } from './depth-map'
import { dequantizeNearness } from './storage'

const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const
const IMAGENET_STD = [0.229, 0.224, 0.225] as const

/** Longest side of the colour image kept on the GPU for display. */
export const MAX_COLOUR_SIDE = 2048

/**
 * Model input size for a source image. Follows the image's aspect ratio with
 * the long side near `resolution`, rounded to the model's `multiple`.
 */
export function inferenceSize(
  model: Pick<DepthModelSpec, 'fixedSize' | 'multiple'>,
  sourceWidth: number,
  sourceHeight: number,
  resolution: number,
): [number, number] {
  if (model.fixedSize)
    return [model.fixedSize[0], model.fixedSize[1]]
  if (!(sourceWidth > 0) || !(sourceHeight > 0))
    throw new Error(`Invalid source size ${sourceWidth}x${sourceHeight}.`)
  const multiple = Math.max(1, Math.round(model.multiple ?? 1))
  const scale = resolution / Math.max(sourceWidth, sourceHeight)
  const snap = (value: number): number => Math.max(multiple, Math.round((value * scale) / multiple) * multiple)
  return [
    snap(sourceWidth),
    snap(sourceHeight),
  ]
}

/** Interleaved RGBA bytes to planar float32 RGB (NCHW without the batch axis). */
export function rgbaToNchw(
  rgba: ArrayLike<number>,
  width: number,
  height: number,
  normalization: DepthModelSpec['normalization'],
): Float32Array {
  const pixels = width * height
  if (rgba.length < pixels * 4)
    throw new Error(`Expected ${pixels * 4} RGBA bytes for ${width}x${height}, got ${rgba.length}.`)
  const output = new Float32Array(pixels * 3)
  for (let channel = 0; channel < 3; channel += 1) {
    const mean = normalization === 'imagenet'
      ? IMAGENET_MEAN[channel]!
      : 0
    const std = normalization === 'imagenet'
      ? IMAGENET_STD[channel]!
      : 1
    const plane = channel * pixels
    for (let pixel = 0; pixel < pixels; pixel += 1)
      output[plane + pixel] = (rgba[pixel * 4 + channel]! / 255 - mean) / std
  }
  return output
}

/** Fit `width`×`height` inside `maxSide`, never upscaling. */
export function fitWithin(width: number, height: number, maxSide: number): [number, number] {
  const scale = Math.min(1, maxSide / Math.max(width, height))
  return [
    Math.max(1, Math.round(width * scale)),
    Math.max(1, Math.round(height * scale)),
  ]
}

type Context2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D

interface Scratch {
  canvas: HTMLCanvasElement | OffscreenCanvas
  context: Context2D
}

function createScratch(): Scratch {
  const canvas = typeof OffscreenCanvas === 'undefined'
    ? document.createElement('canvas')
    : new OffscreenCanvas(1, 1)
  const context = canvas.getContext('2d', { willReadFrequently: true }) as Context2D | null
  if (!context)
    throw new Error('[img-auto-parallax] 2D canvas context is unavailable.')
  return { canvas, context }
}

function drawScaled(scratch: Scratch, source: CanvasImageSource, width: number, height: number): Uint8ClampedArray {
  const { canvas, context } = scratch
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width
    canvas.height = height
  }
  context.imageSmoothingEnabled = true
  context.imageSmoothingQuality = 'high'
  context.clearRect(0, 0, width, height)
  context.drawImage(source, 0, 0, width, height)
  return context.getImageData(0, 0, width, height).data
}

export function sourceSize(source: CanvasImageSource): [number, number] {
  if (typeof HTMLImageElement !== 'undefined' && source instanceof HTMLImageElement)
    return [source.naturalWidth, source.naturalHeight]
  if (typeof HTMLVideoElement !== 'undefined' && source instanceof HTMLVideoElement)
    return [source.videoWidth, source.videoHeight]
  if ('displayWidth' in source && 'displayHeight' in source) {
    return [
      Number(source.displayWidth ?? 0),
      Number(source.displayHeight ?? 0),
    ]
  }
  const sized = source as { width?: number, height?: number }
  return [
    Number(sized.width ?? 0),
    Number(sized.height ?? 0),
  ]
}

export interface PreparedModelInput {
  /** Model input, planar RGB. */
  nchw: Float32Array
  /** Model input size, which is also the depth output size. */
  depthSize: [number, number]
}

export interface PreparedFrame extends PreparedModelInput {
  /** Display colour at the source aspect ratio. */
  rgba: Uint8ClampedArray
  colourSize: [number, number]
}

/** Reusable canvas for model input preprocessing only (no full-res colour readback). */
export function createModelPreprocessor() {
  const modelScratch = createScratch()
  return (source: CanvasImageSource, model: DepthModelSpec, resolution: number): PreparedModelInput => {
    const [width, height] = sourceSize(source)
    const depthSize = inferenceSize(model, width, height, resolution)
    const modelRgba = drawScaled(modelScratch, source, depthSize[0], depthSize[1])
    return {
      nchw: rgbaToNchw(modelRgba, depthSize[0], depthSize[1], model.normalization),
      depthSize,
    }
  }
}

/** Reusable canvases for preprocessing (model input + display colour). Not safe for concurrent use. */
export function createPreprocessor() {
  const prepareModel = createModelPreprocessor()
  const displayScratch = createScratch()
  return (source: CanvasImageSource, model: DepthModelSpec, resolution: number): PreparedFrame => {
    const [width, height] = sourceSize(source)
    const { nchw, depthSize } = prepareModel(source, model, resolution)
    const colourSize = fitWithin(width, height, MAX_COLOUR_SIDE)
    const rgba = drawScaled(displayScratch, source, colourSize[0], colourSize[1])
    return {
      nchw,
      depthSize,
      rgba,
      colourSize,
    }
  }
}

export interface PrecompiledFrame {
  /** Nearness, 0..1, read from a precompiled depth map. */
  nearness: Float32Array
  depthSize: [number, number]
  rgba: Uint8ClampedArray
  colourSize: [number, number]
}

let precompiledScratch: { display: Scratch, depth: Scratch } | undefined

function getPrecompiledScratch(): { display: Scratch, depth: Scratch } {
  return precompiledScratch ??= {
    display: createScratch(),
    depth: createScratch(),
  }
}

/** Colour at display size, as kept on the GPU. */
function readColour(source: CanvasImageSource): Pick<PrecompiledFrame, 'rgba' | 'colourSize'> {
  const [width, height] = sourceSize(source)
  if (!width || !height)
    throw new Error('[img-auto-parallax] source has no intrinsic size.')
  const colourSize = fitWithin(width, height, MAX_COLOUR_SIDE)
  const rgba = drawScaled(getPrecompiledScratch().display, source, colourSize[0], colourSize[1])
  return { rgba, colourSize }
}

/** Decode a grayscale depth image/canvas (red channel, near = bright) into 0..1 nearness. */
export function readNearnessImage(depthMap: CanvasImageSource): { nearness: Float32Array, depthSize: [number, number] } {
  const [dw, dh] = sourceSize(depthMap)
  if (!dw || !dh)
    throw new Error('[img-auto-parallax] depth map has no intrinsic size.')
  const depthRgba = drawScaled(getPrecompiledScratch().depth, depthMap, dw, dh)
  return {
    nearness: rgbaToNearness(depthRgba, dw * dh),
    depthSize: [dw, dh],
  }
}

/** Colour at display size plus a depth map stored by `cache-depth-map`. */
export function readStored(source: CanvasImageSource, map: StoredDepthMap): PrecompiledFrame {
  return {
    ...readColour(source),
    nearness: dequantizeNearness(map),
    depthSize: [map.width, map.height],
  }
}

/** Colour at display size plus a decoded depth map (red channel, near = bright). */
export function readPrecompiled(source: CanvasImageSource, depthMap: CanvasImageSource): PrecompiledFrame {
  const { rgba, colourSize } = readColour(source)
  const { nearness, depthSize } = readNearnessImage(depthMap)
  return {
    nearness,
    depthSize,
    rgba,
    colourSize,
  }
}
