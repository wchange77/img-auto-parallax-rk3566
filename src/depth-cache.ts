import type { Buffer, Compute, Gpu } from 'vgpu'
import type { DepthModelSpec } from './models'
import type { PrecompiledFrame, PreparedFrame } from './preprocess'
import type { ModelSession } from './runtime'
import type { StoredDepthMap } from './storage'
import { compute } from 'vgpu'
import { normalizeDepth } from './depth-map'
import copyDepthWgsl from './shaders/copy-depth.wgsl'
import { quantizeNearness } from './storage'

/** A model's raw output, kept on the GPU, with the frame it was estimated from. */
export interface ModelDepth {
  readonly kind: 'model'
  readonly gpu: Gpu
  readonly model: DepthModelSpec
  readonly depth: Buffer
  readonly frame: Omit<PreparedFrame, 'nchw'>
}

/** A decoded precompiled depth map, on the CPU. */
interface PrecompiledDepth {
  readonly kind: 'precompiled'
  readonly frame: PrecompiledFrame
}

export type CachedDepth = ModelDepth | PrecompiledDepth

interface Entry {
  promise: Promise<CachedDepth>
  value?: CachedDepth
  bytes: number
  disposed: boolean
}

/**
 * Bytes of finished results kept around for reuse: the same image in other
 * elements (e.g. stacked `layer`s), or this one after it scrolls back into view.
 */
const BUDGET = 96 * 1024 * 1024

/** Insertion order doubles as recency: a hit moves its entry to the end. */
const entries = new Map<string, Entry>()
const disposedValues = new WeakSet<CachedDepth>()

function sizeOf(value: CachedDepth): number {
  return value.kind === 'model'
    ? value.depth.gpu.size + value.frame.rgba.byteLength
    : value.frame.nearness.byteLength + value.frame.rgba.byteLength
}

function dispose(entry: Entry): void {
  entry.disposed = true
  if (!entry.value)
    return
  disposedValues.add(entry.value)
  if (entry.value.kind === 'model') {
    try {
      entry.value.depth.dispose()
    }
    catch {}
  }
}

/** Drop the least recently used finished results until under budget, keeping the newest. */
function trim(): void {
  let total = 0
  for (const entry of entries.values())
    total += entry.bytes
  for (const [key, entry] of entries) {
    if (total <= BUDGET || entries.size <= 1)
      break
    if (!entry.value)
      continue
    entries.delete(key)
    total -= entry.bytes
    dispose(entry)
  }
}

/**
 * The depth for `key`, estimated once and shared. Concurrent requests wait for the
 * same estimate; a failed one is not kept, so it can be retried.
 */
export function getDepth(key: string, create: () => Promise<CachedDepth>): Promise<CachedDepth> {
  const hit = entries.get(key)
  if (hit) {
    entries.delete(key)
    entries.set(key, hit)
    return hit.promise
  }
  const entry: Entry = {
    promise: create(),
    bytes: 0,
    disposed: false,
  }
  entries.set(key, entry)
  entry.promise.then((value) => {
    entry.value = value
    if (entry.disposed) {
      dispose(entry)
      return
    }
    entry.bytes = sizeOf(value)
    trim()
  }, () => {
    if (entries.get(key) === entry)
      entries.delete(key)
  })
  return entry.promise
}

/** Whether a result for `key` is held (or being computed). */
export function hasDepth(key: string): boolean {
  return entries.has(key)
}

/** Whether a result was evicted (its GPU buffer freed) before it could be used. */
export function isDisposed(value: CachedDepth): boolean {
  return disposedValues.has(value)
}

/** Forget one result, so the next request estimates afresh. */
export function forgetDepth(key: string): void {
  const entry = entries.get(key)
  if (!entry)
    return
  entries.delete(key)
  dispose(entry)
}

const copiers = new WeakMap<Gpu, Compute>()

/** Run the model and keep its output in a buffer of our own. */
export async function estimateDepth(
  session: ModelSession,
  source: CanvasImageSource,
  resolution: number,
): Promise<ModelDepth> {
  const { gpu, model } = session
  let result: ModelDepth | undefined
  await session.estimate(source, { resolution }, (depth, prepared) => {
    const count = prepared.depthSize[0] * prepared.depthSize[1]
    const copy = gpu.device.createBuffer({
      size: Math.max(4, count * 4),
      // copy_src: read back to persist it (`cache-depth-map`).
      usage: ['storage', 'copy_dst', 'copy_src'],
      label: 'img-auto-parallax-depth-cache',
    })
    try {
      let copier = copiers.get(gpu)
      if (!copier) {
        copier = compute(gpu, copyDepthWgsl, { label: 'img-auto-parallax-copy-depth' })
        copiers.set(gpu, copier)
      }
      copier.set({
        uniforms: { count },
        source: depth,
        copy,
      })
      copier.dispatch(Math.ceil(count / 64))
    }
    catch (error) {
      copy.dispose()
      throw error
    }
    result = {
      kind: 'model',
      gpu,
      model,
      depth: copy,
      frame: {
        depthSize: prepared.depthSize,
        rgba: prepared.rgba,
        colourSize: prepared.colourSize,
      },
    }
  })
  if (!result)
    throw new Error('[img-auto-parallax] the model produced no depth.')
  return result
}

/** A model result read back from the GPU as 0..1 nearness, in its stored 8-bit form. */
export async function readModelDepth(result: ModelDepth): Promise<StoredDepthMap> {
  const [width, height] = result.frame.depthSize
  const raw = new Float32Array(await result.depth.read(width * height * 4))
  return quantizeNearness(normalizeDepth(raw, result.model.output), width, height)
}
