import type { Buffer, Gpu } from 'vgpu'
import type { DepthModelOption, DepthModelSpec } from './models'
import type { Ort, OrtSession, OrtTensor } from './ort'
import type { PreparedFrame, PreparedModelInput } from './preprocess'
import type { DepthMapCache, ModelCache } from './storage'
import { DEFAULT_MODEL, resolveModel } from './models'
import { adoptOrtDevice, assertGpuTensor, createSession, fetchModel, loadOrt, withWrappedTensor } from './ort'
import { createModelPreprocessor, createPreprocessor } from './preprocess'
import { readModel, writeModel } from './storage'

export interface ModelProgress {
  /** URL of the model being downloaded. */
  url: string
  /** Bytes downloaded so far. */
  loaded: number
  /** Total bytes, when the server reports it. */
  total?: number
}

export interface ImgAutoParallaxConfig {
  /**
   * Default model for elements without a `model` attribute:
   * `'depth-anything'` (default), `'midas'`, `'fastdepth'`, a registered name, or a spec.
   */
  model: DepthModelOption
  /** Override where ONNX Runtime loads its `.wasm` files from. Only read before the first load. */
  wasmPaths?: string
  /** Model download progress. A model read from `cacheModel` reports once, complete. */
  onProgress?: (progress: ModelProgress) => void
  /**
   * Keep downloaded models across page loads: `'cache-api'` (Cache API), `'indexeddb'`,
   * or `'none'` / `false` (default: only the browser's HTTP cache).
   * An element's `cache-model` attribute overrides it.
   */
  cacheModel?: ModelCache | false
  /**
   * Keep estimated depth maps across page loads, so a later visit shows the effect
   * without loading the model: `'session'` (sessionStorage), `'indexeddb'`,
   * or `'none'` / `false` (default). An element's `cache-depth-map` attribute overrides it.
   */
  cacheDepthMap?: DepthMapCache | false
}

const config: ImgAutoParallaxConfig = { model: DEFAULT_MODEL }

/** The global model cache, as a {@link ModelCache}. */
export function getModelCache(): ModelCache {
  return config.cacheModel || 'none'
}

/** The global depth map cache, as a {@link DepthMapCache}. */
export function getDepthMapCache(): DepthMapCache {
  return config.cacheDepthMap || 'none'
}

interface Core {
  ort: Ort
  supportsF16: boolean
}

let core: Promise<Core> | undefined

/** Fires `change` when the default model changes, so elements can re-estimate. */
export const configEvents: EventTarget = new EventTarget()

/**
 * Configure the shared runtime. Can be called at any time; changing `model`
 * re-estimates every element that has no `model` attribute of its own.
 */
export function configure(options: Partial<ImgAutoParallaxConfig>): void {
  const modelChanged = 'model' in options && options.model !== config.model
  if (options.wasmPaths !== undefined && core && options.wasmPaths !== config.wasmPaths)
    console.warn('[img-auto-parallax] wasmPaths only applies before the first model loads.')
  Object.assign(config, options)
  if (modelChanged)
    configEvents.dispatchEvent(new Event('change'))
}

export function getDefaultModel(): DepthModelOption {
  return config.model
}

let warnedWebGpu = false

/**
 * Report, once per page, that WebGPU could not start.
 * Later failures (more elements, more models) stay quiet.
 */
export function warnWebGpuUnavailable(reason?: unknown): void {
  if (warnedWebGpu)
    return
  warnedWebGpu = true
  const insecure = typeof isSecureContext !== 'undefined' && !isSecureContext
  const hint = insecure
    ? ' WebGPU needs a secure context: serve the page over https:// (or localhost).'
    : ''
  console.warn(`[img-auto-parallax] WebGPU could not start.${hint}`, ...(reason === undefined
    ? []
    : [reason]))
}

/** Synchronous check: does this browser expose WebGPU at all? */
export function hasWebGpu(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator && !!navigator.gpu
}

/** Resolves `true` once the given (or default) model runs on this device, `false` if it cannot. */
export async function isSupported(model: DepthModelOption = config.model): Promise<boolean> {
  return getModelSession(model).then(() => true, () => false)
}

/** Start downloading a model and creating its GPU session ahead of time. */
export function preload(model: DepthModelOption = config.model): Promise<void> {
  return getModelSession(model).then(() => undefined)
}

export interface EstimateOptions {
  /** Long side of the model input, in pixels. */
  resolution: number
}

export interface ModelSession {
  readonly gpu: Gpu
  readonly model: DepthModelSpec
  /** Stable identity of the resolved model (its URL). */
  readonly key: string
  /**
   * Run the model on a frame (also capturing display-resolution RGBA). `consume`
   * receives the GPU-resident result and must use it synchronously; it is released right afterwards.
   */
  estimate: (
    source: CanvasImageSource,
    options: EstimateOptions,
    consume: (depth: Buffer, prepared: PreparedFrame) => void,
  ) => Promise<void>
  /**
   * Run the model on a frame without reading back display-resolution colour bytes.
   * Ideal when colour is uploaded straight to the GPU (e.g. `<video>` or DOM-in-Canvas).
   */
  estimateDepth: (
    source: CanvasImageSource,
    options: EstimateOptions,
    consume: (depth: Buffer, depthSize: [number, number]) => void,
  ) => Promise<void>
}

/** vgpu wrapper of ONNX Runtime's device; exists once the first session is created. */
let sharedGpu: Promise<Gpu> | undefined
const sessions = new Map<string, Promise<ModelSession>>()
let preprocessor: ReturnType<typeof createPreprocessor> | undefined
let modelPreprocessor: ReturnType<typeof createModelPreprocessor> | undefined

// One device, one queue: WASM asyncify cannot be re-entered concurrently, so both
// session creation and inference run one at a time across all models.
let queue: Promise<unknown> = Promise.resolve()

function enqueue<T>(work: () => Promise<T>): Promise<T> {
  const job = queue.then(work)
  queue = job.catch(() => undefined)
  return job
}

function getCore(): Promise<Core> {
  core ??= (async () => {
    if (!hasWebGpu()) {
      warnWebGpuUnavailable()
      throw new Error('WebGPU is not available.')
    }
    const adapter = await navigator.gpu.requestAdapter().catch((error: unknown) => {
      warnWebGpuUnavailable(error)
      throw error
    })
    if (!adapter) {
      const error = new Error('No WebGPU adapter is available.')
      warnWebGpuUnavailable(error)
      throw error
    }
    const ort = await loadOrt(adapter, config.wasmPaths)
    return {
      ort,
      supportsF16: adapter.features.has('shader-f16'),
    }
  })()
  return core
}

/**
 * The shared session for a model, created on first use and cached in memory.
 * `cache` decides where the model file is kept across page loads; it only
 * matters to the call that downloads it.
 */
export async function getModelSession(option: DepthModelOption, cache: ModelCache = getModelCache()): Promise<ModelSession> {
  const { ort, supportsF16 } = await getCore()
  const model = resolveModel(option, supportsF16)
  const key = String(model.url)
  let session = sessions.get(key)
  if (!session) {
    // A model's storage slot: its name, or its URL for an inline spec.
    const slot = typeof option === 'string'
      ? option
      : key
    session = createModelSession(ort, model, key, supportsF16, cache, slot)
    sessions.set(key, session)
    // Let a failed download be retried later.
    session.catch((error) => {
      sessions.delete(key)
      console.warn(`[img-auto-parallax] model ${key} unavailable, images stay static:`, error)
    })
  }
  return session
}

/** The model file: from `cache` when stored there, otherwise downloaded (and stored in `slot`). */
async function loadModelBytes(key: string, cache: ModelCache, slot: string): Promise<Uint8Array> {
  const onProgress = config.onProgress
  const stored = await readModel(cache, slot, key)
  if (stored) {
    onProgress?.({ url: key, loaded: stored.byteLength, total: stored.byteLength })
    return stored
  }
  const bytes = await fetchModel(key, onProgress && ((loaded, total) => onProgress({ url: key, loaded, total })))
  void writeModel(cache, slot, key, bytes)
  return bytes
}

async function createModelSession(ort: Ort, model: DepthModelSpec, key: string, supportsF16: boolean, cache: ModelCache, slot: string): Promise<ModelSession> {
  if (model.requiresF16 && !supportsF16)
    throw new Error(`${model.label ?? key} needs the WebGPU "shader-f16" feature, which this GPU lacks.`)
  const bytes = await loadModelBytes(key, cache, slot)
  const session: OrtSession = await enqueue(() => createSession(ort, bytes, model.label ?? key, { logSeverityLevel: 3 }))
  sharedGpu ??= adoptOrtDevice(ort)
  const gpu = await sharedGpu

  async function runPrepared<T extends PreparedModelInput>(
    prepared: T,
    consume: (depth: Buffer, prepared: T) => void,
  ): Promise<void> {
    const [width, height] = prepared.depthSize
    const input = new ort.Tensor('float32', prepared.nchw, [1, 3, height, width])
    let outputs: Record<string, OrtTensor> | undefined
    try {
      outputs = await session.run({ [model.inputName]: input })
      const raw = assertGpuTensor(outputs[model.outputName], prepared.depthSize, 'img-auto-parallax')
      await withWrappedTensor(gpu, raw, depth => consume(depth, prepared))
    }
    finally {
      for (const tensor of new Set([
        ...Object.values(outputs ?? {}),
        input,
      ])) {
        try {
          tensor.dispose()
        }
        catch {}
      }
    }
  }

  return {
    gpu,
    model,
    key,
    estimate(source, options, consume) {
      return enqueue(() => {
        preprocessor ??= createPreprocessor()
        return runPrepared(preprocessor(source, model, options.resolution), consume)
      })
    },
    estimateDepth(source, options, consume) {
      return enqueue(() => {
        modelPreprocessor ??= createModelPreprocessor()
        return runPrepared(modelPreprocessor(source, model, options.resolution), (depth, prepared) => {
          consume(depth, prepared.depthSize)
        })
      })
    },
  }
}

let standaloneGpu: Promise<Gpu> | undefined

/**
 * A GPU for elements that only render (precompiled depth maps): ONNX Runtime's
 * device when it already exists, otherwise a plain vgpu device, so no model or
 * wasm is ever loaded.
 */
export async function getRenderGpu(): Promise<Gpu> {
  if (sharedGpu)
    return sharedGpu
  standaloneGpu ??= (async () => {
    if (!hasWebGpu())
      throw new Error('WebGPU is not available.')
    const { init } = await import('vgpu')
    return init()
  })()
  standaloneGpu.catch((error: unknown) => {
    warnWebGpuUnavailable(error)
    standaloneGpu = undefined
  })
  return standaloneGpu
}
