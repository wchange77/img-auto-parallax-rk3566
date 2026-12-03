import type { DepthModelSpec } from './models'

/**
 * Raw model output to 0..1 nearness (1 = nearest), matching the GPU path
 * (reduce-range.wgsl + normalize-depth.wgsl), so precompiled maps look the same.
 */
export function normalizeDepth(raw: ArrayLike<number>, output: DepthModelSpec['output']): Float32Array {
  const out = new Float32Array(raw.length)
  if (output.kind === 'metric') {
    const near = Math.max(output.near, 1e-3)
    const far = Math.max(output.far, near * 1.001)
    const span = Math.log(far / near)
    for (let i = 0; i < raw.length; i++) {
      const value = raw[i]!
      if (Number.isNaN(value))
        continue
      const d = Math.min(far, Math.max(near, value))
      out[i] = Math.min(1, Math.max(0, 1 - Math.log(d / near) / span))
    }
    return out
  }
  let lo = Infinity
  let hi = -Infinity
  for (let i = 0; i < raw.length; i++) {
    const value = raw[i]!
    if (Number.isNaN(value))
      continue
    if (value < lo)
      lo = value
    if (value > hi)
      hi = value
  }
  const span = hi - lo
  if (!(span > 0))
    return out
  for (let i = 0; i < raw.length; i++) {
    const value = raw[i]!
    out[i] = Number.isNaN(value)
      ? 0
      : (value - lo) / span
  }
  return out
}

/** Box-filtered (area) RGBA resize, for decoding images outside the browser. */
export function resizeRgba(
  src: ArrayLike<number>,
  sw: number,
  sh: number,
  dw: number,
  dh: number,
): Uint8ClampedArray {
  const dst = new Uint8ClampedArray(dw * dh * 4)
  const sx = sw / dw
  const sy = sh / dh
  for (let y = 0; y < dh; y++) {
    const y0 = Math.floor(y * sy)
    const y1 = Math.max(y0 + 1, Math.min(sh, Math.floor((y + 1) * sy)))
    for (let x = 0; x < dw; x++) {
      const x0 = Math.floor(x * sx)
      const x1 = Math.max(x0 + 1, Math.min(sw, Math.floor((x + 1) * sx)))
      let r = 0
      let g = 0
      let b = 0
      let a = 0
      for (let yy = y0; yy < y1; yy++) {
        for (let xx = x0; xx < x1; xx++) {
          const p = (yy * sw + xx) * 4
          r += src[p]!
          g += src[p + 1]!
          b += src[p + 2]!
          a += src[p + 3]!
        }
      }
      const n = (y1 - y0) * (x1 - x0)
      const o = (y * dw + x) * 4
      dst[o] = r / n
      dst[o + 1] = g / n
      dst[o + 2] = b / n
      dst[o + 3] = a / n
    }
  }
  return dst
}

/**
 * Nearness (0..1) to grayscale RGBA bytes: the precompiled depth map format.
 * `levels` (2–256, default 256) rounds to that many evenly spaced grays, which
 * PNG compresses far better.
 */
export function nearnessToRgba(nearness: ArrayLike<number>, levels = 256): Uint8ClampedArray {
  const steps = Math.min(255, Math.max(1, Math.round(levels) - 1))
  const rgba = new Uint8ClampedArray(nearness.length * 4)
  for (let i = 0; i < nearness.length; i++) {
    const v = Math.round(Math.round(Math.min(1, Math.max(0, nearness[i]!)) * steps) * 255 / steps)
    rgba[i * 4] = v
    rgba[i * 4 + 1] = v
    rgba[i * 4 + 2] = v
    rgba[i * 4 + 3] = 255
  }
  return rgba
}

/** Grayscale RGBA bytes (red channel) back to nearness. */
export function rgbaToNearness(rgba: ArrayLike<number>, pixels: number): Float32Array {
  const out = new Float32Array(pixels)
  for (let i = 0; i < pixels; i++)
    out[i] = rgba[i * 4]! / 255
  return out
}

/** Conventional depth map path for an image: `photo.jpg` → `photo.depth.png`. */
export function depthMapPath(image: string, suffix = '.depth.png'): string {
  return image.replace(/\.[^./\\]+$/, '') + suffix
}

const JBU_RADIUS = 2
const JBU_SIGMA_SPACE = 1.0
const JBU_SIGMA_RANGE = 0.08

/**
 * Joint bilateral upsampling of nearness to the colour image's size, guided by
 * its colours, so depth edges follow the photo's edges. The CPU twin of
 * shaders/upsample-depth.wgsl (precompiled maps match what the GPU computes).
 */
export function jointBilateralUpsample(
  low: ArrayLike<number>,
  lw: number,
  lh: number,
  rgba: ArrayLike<number>,
  hw: number,
  hh: number,
): Float32Array {
  const high = new Float32Array(hw * hh)
  const sx = hw / lw
  const sy = hh / lh
  const space = 2 * JBU_SIGMA_SPACE * JBU_SIGMA_SPACE
  const range = 2 * JBU_SIGMA_RANGE * JBU_SIGMA_RANGE * 255 * 255
  // The guide colour at every low-res texel centre, precomputed.
  const guide = new Float32Array(lw * lh * 3)
  for (let y = 0; y < lh; y++) {
    const py = Math.min(hh - 1, Math.floor((y + 0.5) * sy))
    for (let x = 0; x < lw; x++) {
      const px = Math.min(hw - 1, Math.floor((x + 0.5) * sx))
      const p = (py * hw + px) * 4
      const g = (y * lw + x) * 3
      guide[g] = rgba[p]!
      guide[g + 1] = rgba[p + 1]!
      guide[g + 2] = rgba[p + 2]!
    }
  }
  for (let y = 0; y < hh; y++) {
    const qy = (y + 0.5) / sy - 0.5
    const by = Math.floor(qy)
    for (let x = 0; x < hw; x++) {
      const qx = (x + 0.5) / sx - 0.5
      const bx = Math.floor(qx)
      const p = (y * hw + x) * 4
      const r = rgba[p]!
      const g = rgba[p + 1]!
      const b = rgba[p + 2]!
      let sum = 0
      let weight = 0
      for (let dy = -JBU_RADIUS; dy <= JBU_RADIUS + 1; dy++) {
        const jy = Math.min(lh - 1, Math.max(0, by + dy))
        const ddy = jy - qy
        for (let dx = -JBU_RADIUS; dx <= JBU_RADIUS + 1; dx++) {
          const jx = Math.min(lw - 1, Math.max(0, bx + dx))
          const ddx = jx - qx
          const j = jy * lw + jx
          const cr = guide[j * 3]! - r
          const cg = guide[j * 3 + 1]! - g
          const cb = guide[j * 3 + 2]! - b
          const w = Math.exp(-(ddx * ddx + ddy * ddy) / space) * Math.exp(-(cr * cr + cg * cg + cb * cb) / range) + 1e-6
          sum += low[j]! * w
          weight += w
        }
      }
      high[y * hw + x] = sum / weight
    }
  }
  return high
}
