/** Describes an ONNX depth model the runtime can drive. */
export interface DepthModelSpec {
  /** Location of the `.onnx` file. */
  url: string | URL
  /** Graph input name (NCHW float32). */
  inputName: string
  /** Graph output name (float32, `[1, H, W]` or `[1, 1, H, W]`). */
  outputName: string
  /**
   * Input sizes are rounded to a multiple of this (the ViT patch size for
   * Depth Anything). Ignored when `fixedSize` is set.
   */
  multiple?: number
  /** Fixed `[width, height]` input. When omitted, the input follows each image's aspect ratio. */
  fixedSize?: readonly [number, number]
  /** How RGB is normalised before inference: ImageNet mean/std, or plain 0–1. */
  normalization: 'imagenet' | 'unit'
  /**
   * How to read the output. `relative`: larger values are nearer (inverse
   * depth, auto-ranged per image). `metric`: metres, mapped with a log scale.
   */
  output: { kind: 'relative' } | { kind: 'metric', near: number, far: number }
  /** Needs the WebGPU `shader-f16` feature (fp16 weights). */
  requiresF16?: boolean
  /** Used instead when `requiresF16` is set and the GPU lacks `shader-f16`. */
  fallback?: DepthModelSpec
  /** Human-readable name, for pickers and logs. */
  label?: string
  /** Download size in bytes, when known. */
  bytes?: number
}

export type DepthModelPreset = 'depth-anything' | 'midas' | 'fastdepth'

const HF_DEPTH_ANYTHING = 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/'

/**
 * Depth Anything V2 Small (Apache-2.0). The q4f16 build (19 MB) ships inside
 * this package; GPUs without `shader-f16` get the q4 build (27 MB) from
 * Hugging Face instead. Input follows each image's aspect ratio.
 */
const depthAnything: DepthModelSpec = {
  url: new URL('../models/depth-anything-v2-small-q4f16.onnx', import.meta.url),
  label: 'Depth Anything V2 small',
  bytes: 19_126_267,
  inputName: 'pixel_values',
  outputName: 'predicted_depth',
  multiple: 14,
  normalization: 'imagenet',
  output: { kind: 'relative' },
  requiresF16: true,
  fallback: {
    url: `${HF_DEPTH_ANYTHING}model_q4.onnx`,
    label: 'Depth Anything V2 small',
    bytes: 27_404_416,
    inputName: 'pixel_values',
    outputName: 'predicted_depth',
    multiple: 14,
    normalization: 'imagenet',
    output: { kind: 'relative' },
  },
}

/** MiDaS v2.1 small (MIT, 64 MB), loaded on demand. The graph applies ImageNet normalisation itself. */
const midas: DepthModelSpec = {
  url: 'https://vgpu.sh/models/depth/midas-v21-small-256.onnx',
  label: 'MiDaS v2.1 small',
  bytes: 66_764_249,
  inputName: '0',
  outputName: '797',
  fixedSize: [256, 256],
  normalization: 'unit',
  output: { kind: 'relative' },
}

/** FastDepth (MIT, 5 MB), bundled. Fast and coarse; outputs metres. */
const fastdepth: DepthModelSpec = {
  url: new URL('../models/fastdepth-320x256.onnx', import.meta.url),
  label: 'FastDepth',
  bytes: 5_420_454,
  inputName: 'input.1',
  outputName: '424',
  fixedSize: [320, 256],
  normalization: 'unit',
  output: { kind: 'metric', near: 0.6, far: 8 },
}

/**
 * The built-in models. Bundlers that understand `new URL(…, import.meta.url)`
 * (Vite, webpack 5, Rollup) emit the bundled files as assets automatically.
 */
export const MODEL_PRESETS: Record<DepthModelPreset, DepthModelSpec> = {
  'depth-anything': depthAnything,
  'midas': midas,
  'fastdepth': fastdepth,
}

export const DEFAULT_MODEL: DepthModelPreset = 'depth-anything'

const registry = new Map<string, DepthModelSpec>(Object.entries(MODEL_PRESETS))

/**
 * Register a custom model under a name, so elements can pick it with
 * `model="name"`. Re-registering a name replaces it for future estimates.
 */
export function registerModel(name: string, spec: DepthModelSpec): void {
  registry.set(name, spec)
}

/** Names usable in the `model` attribute: the presets and registered models. */
export function listModels(): string[] {
  return [
    ...registry.keys(),
  ]
}

/** A preset or registered name, or a full spec. */
export type DepthModelOption = DepthModelPreset | (string & {}) | DepthModelSpec

/** Resolve a model option to the spec that runs on this GPU. */
export function resolveModel(option: DepthModelOption, supportsF16: boolean): DepthModelSpec {
  const spec = typeof option === 'object'
    ? option
    : registry.get(option)
  if (!spec)
    throw new Error(`[img-auto-parallax] unknown model "${String(option)}". Known: ${listModels().join(', ')}.`)
  if (spec.requiresF16 && !supportsF16 && spec.fallback)
    return spec.fallback
  return spec
}
