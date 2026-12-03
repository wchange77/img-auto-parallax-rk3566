import type { Buffer, Gpu } from 'vgpu'

export type Ort = typeof import('onnxruntime-web/webgpu')
export type OrtTensor = import('onnxruntime-web/webgpu').Tensor
export type OrtSession = import('onnxruntime-web/webgpu').InferenceSession

/** Import ONNX Runtime Web (WebGPU build) and point it at `adapter`. */
export async function loadOrt(adapter: GPUAdapter, wasmPaths?: string): Promise<Ort> {
  const ort = await import('onnxruntime-web/webgpu') as Ort
  ort.env.webgpu.adapter = adapter
  ort.env.wasm.numThreads = 1
  if (wasmPaths)
    ort.env.wasm.wasmPaths = wasmPaths
  return ort
}

/** Download a model, reporting progress when the response streams. */
export async function fetchModel(
  url: string,
  onProgress?: (loaded: number, total?: number) => void,
): Promise<Uint8Array> {
  const response = await fetch(url)
  if (!response.ok)
    throw new Error(`Model ${url} failed to load (HTTP ${response.status}).`)

  const total = Number(response.headers.get('content-length')) || undefined
  if (!response.body || !onProgress)
    return new Uint8Array(await response.arrayBuffer())

  const reader = response.body.getReader()
  const chunks: Uint8Array[] = []
  let loaded = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done)
      break
    chunks.push(value)
    loaded += value.byteLength
    onProgress(loaded, total)
  }
  const bytes = new Uint8Array(loaded)
  let offset = 0
  for (const chunk of chunks) {
    bytes.set(chunk, offset)
    offset += chunk.byteLength
  }
  return bytes
}

/** Create a WebGPU session whose outputs stay on the GPU. */
export async function createSession(
  ort: Ort,
  bytes: Uint8Array,
  label: string,
  sessionOptions?: Record<string, unknown>,
): Promise<OrtSession> {
  try {
    return await ort.InferenceSession.create(bytes, {
      executionProviders: ['webgpu'],
      preferredOutputLocation: 'gpu-buffer',
      ...sessionOptions,
    })
  }
  catch (error) {
    throw new Error(`Could not create a WebGPU session for ${label}.`, { cause: error })
  }
}

/**
 * Wrap ONNX Runtime's GPUDevice with vgpu so rendering shares the device, and
 * tensors never leave the GPU. Only valid after the first session exists.
 */
export async function adoptOrtDevice(ort: Ort): Promise<Gpu> {
  const device = await ort.env.webgpu.device as GPUDevice | undefined
  if (!device)
    throw new Error('ONNX Runtime did not expose its GPUDevice.')
  const { initFromDevice } = await import('vgpu')
  const gpu = await initFromDevice(device)
  if (gpu.gpu !== device || gpu.device.gpu !== device)
    throw new Error('vgpu adopted a different GPUDevice than ONNX Runtime.')
  return gpu
}

/** Checks an output is a GPU-resident float32 tensor ending in `[height, width]`. */
export function assertGpuTensor(
  tensor: OrtTensor | undefined,
  size: readonly [width: number, height: number],
  label: string,
): GPUBuffer {
  if (!tensor)
    throw new Error(`${label}: missing output tensor.`)
  if (tensor.type !== 'float32')
    throw new Error(`${label}: expected float32 output.`)
  const dims = tensor.dims
  const [width, height] = size
  const leading = dims.slice(0, -2).reduce((product, value) => product * value, 1)
  if (dims.length < 2 || dims.at(-1) !== width || dims.at(-2) !== height || leading !== 1)
    throw new Error(`${label}: expected output [..., ${height}, ${width}], got [${dims.join(', ')}].`)
  const raw = tensor.gpuBuffer as GPUBuffer | undefined
  if (!raw || raw.size < width * height * 4)
    throw new Error(`${label}: output is not GPU-resident.`)
  return raw
}

/** Keeps an ORT-owned buffer alive until all submitted vgpu work has flushed. */
export async function withWrappedTensor<T>(
  gpu: Gpu,
  raw: GPUBuffer,
  consume: (buffer: Buffer) => T,
): Promise<T> {
  let wrapped: Buffer | undefined
  let result: T | undefined
  let failure: { error: unknown } | undefined
  try {
    wrapped = gpu.device.wrapBuffer(raw)
    if (wrapped.gpu !== raw)
      throw new Error('wrapBuffer lost GPUBuffer identity.')
    try {
      result = consume(wrapped)
    }
    catch (error) {
      failure = { error }
    }
    try {
      await gpu.device.queue.flush()
    }
    catch (error) {
      failure ??= { error }
    }
  }
  catch (error) {
    failure = { error }
  }
  try {
    wrapped?.dispose()
  }
  catch (error) {
    failure ??= { error }
  }
  if (failure)
    throw failure.error
  return result as T
}
