#!/usr/bin/env node
// Batch depth maps for the gallery: photos/*.jpg -> depths/*.depth.png
// Same pipeline as tools/run_depth.mjs (Depth Anything V2 Small, q4f16, 518 long side,
// multiple-of-14 input, ImageNet norm, auto-range nearness, 128 gray levels).
import { mkdirSync, readdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs'
import { basename, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import * as ort from 'onnxruntime-node'
import jpeg from 'jpeg-js'
import { PNG } from 'pngjs'

const mean = [0.485, 0.456, 0.406]
const std = [0.229, 0.224, 0.225]
const ROOT = fileURLToPath(new URL('..', import.meta.url))
const PHOTOS = join(ROOT, 'gallery/photos')
const DEPTHS = join(ROOT, 'gallery/depths')
const MODEL = join(ROOT, 'models/depth-anything-v2-small-q4f16.onnx')
const RES = Number(process.argv[2] ?? 518)
const LEVELS = Number(process.argv[3] ?? 128)

mkdirSync(DEPTHS, { recursive: true })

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

const session = await ort.InferenceSession.create(MODEL, {
  executionProviders: ['cpu'],
  graphOptimizationLevel: 'all',
})
const inputName = session.inputNames[0]
const files = readdirSync(PHOTOS).filter(f => /\.jpe?g$/i.test(f)).sort()
let done = 0
const t0 = performance.now()

for (const f of files) {
  const out = join(DEPTHS, basename(f, extname(f)) + '.depth.png')
  const img = jpeg.decode(readFileSync(join(PHOTOS, f)), { useTArray: true, formatAsRGBA: true })
  const scale = RES / Math.max(img.width, img.height)
  const snap = v => Math.max(14, Math.round((v * scale) / 14) * 14)
  const W = snap(img.width)
  const H = snap(img.height)
  const rgba = resize(img.data, img.width, img.height, W, H)
  const px = W * H
  const nchw = new Float32Array(px * 3)
  for (let c = 0; c < 3; c++) {
    const m = mean[c]; const s = std[c]
    for (let i = 0; i < px; i++) nchw[c * px + i] = (rgba[i * 4 + c] / 255 - m) / s
  }
  const t = await session.run({ [inputName]: new ort.Tensor('float32', nchw, [1, 3, H, W]) })
  const raw = t[session.outputNames[0]].data
  const dims = t[session.outputNames[0]].dims
  const ow = dims[dims.length - 1]; const oh = dims[dims.length - 2]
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
  process.stdout.write(`[${done}/${files.length}] ${f} ${img.width}x${img.height} -> ${ow}x${oh}\n`)
}
console.log(`done ${done} in ${((performance.now() - t0) / 1000).toFixed(1)}s`)
