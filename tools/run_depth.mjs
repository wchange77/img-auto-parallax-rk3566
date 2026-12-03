#!/usr/bin/env node
// Standalone re-implementation of antfu/img-auto-parallax's depth stage:
//   image -> (resize, ImageNet norm, NCHW) -> ONNX -> predicted_depth -> 0..1 nearness -> 8-bit PNG
// Mirrors packages/img-auto-parallax/src/{preprocess,depth-map,models}.ts
//
// Usage:
//   node tools/run_depth.mjs --image samples/tokyo-street.jpg --out out/tokyo-street.depth.png
//   node tools/run_depth.mjs --model models/fastdepth-320x256.onnx --image x.jpg --out y.png --fixed 320x256 --norm unit --metric 0.6,8
import { readFileSync, writeFileSync } from 'node:fs'
import * as ort from 'onnxruntime-node'
import jpeg from 'jpeg-js'
import { PNG } from 'pngjs'

const IMAGENET_MEAN = [0.485, 0.456, 0.406]
const IMAGENET_STD = [0.229, 0.224, 0.225]

function arg(name, dflt) {
  const i = process.argv.indexOf(`--${name}`)
  return i >= 0 ? process.argv[i + 1] : dflt
}

function decode(path) {
  const buf = readFileSync(path)
  if (buf[0] === 0xff && buf[1] === 0xd8) {
    const img = jpeg.decode(buf, { useTArray: true, formatAsRGBA: true })
    return { width: img.width, height: img.height, data: img.data }
  }
  const img = PNG.sync.read(buf)
  return { width: img.width, height: img.height, data: img.data }
}

// bilinear RGBA resize (canvas `imageSmoothingQuality: high` is close enough for validation)
function resizeRgba(src, sw, sh, dw, dh) {
  const out = new Uint8ClampedArray(dw * dh * 4)
  const xr = sw / dw
  const yr = sh / dh
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, Math.max(0, (y + 0.5) * yr - 0.5))
    const y0 = Math.floor(sy)
    const y1 = Math.min(sh - 1, y0 + 1)
    const wy = sy - y0
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.max(0, (x + 0.5) * xr - 0.5))
      const x0 = Math.floor(sx)
      const x1 = Math.min(sw - 1, x0 + 1)
      const wx = sx - x0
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

function rgbaToNchw(rgba, w, h, norm) {
  const px = w * h
  const out = new Float32Array(px * 3)
  for (let c = 0; c < 3; c++) {
    const mean = norm === 'imagenet' ? IMAGENET_MEAN[c] : 0
    const std = norm === 'imagenet' ? IMAGENET_STD[c] : 1
    for (let i = 0; i < px; i++)
      out[c * px + i] = (rgba[i * 4 + c] / 255 - mean) / std
  }
  return out
}

function inferenceSize(multiple, sw, sh, resolution, fixed) {
  if (fixed) return fixed
  const scale = resolution / Math.max(sw, sh)
  const snap = v => Math.max(multiple, Math.round((v * scale) / multiple) * multiple)
  return [snap(sw), snap(sh)]
}

function normalizeDepth(raw, metric) {
  const out = new Float32Array(raw.length)
  if (metric) {
    const [near, far] = metric
    const span = Math.log(far / near)
    for (let i = 0; i < raw.length; i++) {
      const v = Math.min(far, Math.max(near, raw[i]))
      out[i] = Math.min(1, Math.max(0, 1 - Math.log(v / near) / span))
    }
    return out
  }
  let lo = Infinity
  let hi = -Infinity
  for (let i = 0; i < raw.length; i++) {
    const v = raw[i]
    if (Number.isNaN(v)) continue
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  const span = hi - lo
  if (!(span > 0)) return out
  for (let i = 0; i < raw.length; i++)
    out[i] = Number.isNaN(raw[i]) ? 0 : (raw[i] - lo) / span
  return out
}

const modelPath = arg('model', 'models/depth-anything-v2-small-q4f16.onnx')
const imagePath = arg('image')
const outPath = arg('out')
const size = Number(arg('size', 518))
const multiple = Number(arg('multiple', 14))
const norm = arg('norm', 'imagenet')
const fixedArg = arg('fixed')
const fixed = fixedArg ? fixedArg.split('x').map(Number) : undefined
const metricArg = arg('metric')
const metric = metricArg ? metricArg.split(',').map(Number) : undefined
const levels = Number(arg('levels', 128))

const img = decode(imagePath)
const [w, h] = inferenceSize(multiple, img.width, img.height, size, fixed)
const t0 = performance.now()
const rgba = resizeRgba(img.data, img.width, img.height, w, h)
const nchw = rgbaToNchw(rgba, w, h, norm)
const input = new ort.Tensor('float32', nchw, [1, 3, h, w])

const session = await ort.InferenceSession.create(modelPath, {
  executionProviders: ['cpu'],
  graphOptimizationLevel: 'all',
})
const inputName = session.inputNames[0]
const t1 = performance.now()
const result = await session.run({ [inputName]: input })
const t2 = performance.now()
const outName = session.outputNames[0]
const out = result[outName]
const dims = out.dims
const raw = out.data

const nearness = normalizeDepth(raw, metric)
const oh = dims[dims.length - 2]
const ow = dims[dims.length - 1]
const png = new PNG({ width: ow, height: oh, colorType: 0, inputColorType: 6 })
const steps = Math.min(255, Math.max(1, levels - 1))
const buf = Buffer.alloc(ow * oh * 4)
for (let i = 0; i < ow * oh; i++) {
  const v = Math.round(Math.round(Math.min(1, Math.max(0, nearness[i])) * steps) * 255 / steps)
  buf[i * 4] = v
  buf[i * 4 + 1] = v
  buf[i * 4 + 2] = v
  buf[i * 4 + 3] = 255
}
png.data = buf
writeFileSync(outPath, PNG.sync.write(png, { colorType: 0, inputColorType: 6, deflateLevel: 9 }))

let lo = Infinity
let hi = -Infinity
for (const v of raw) { if (v < lo) lo = v; if (v > hi) hi = v }
console.log(JSON.stringify({
  model: modelPath,
  input: `${w}x${h}`,
  inputName,
  outputName: outName,
  outputDims: dims,
  loadMs: +(t1 - t0).toFixed(1),
  runMs: +(t2 - t1).toFixed(1),
  msPerFrame: +(t2 - t1).toFixed(1),
  rawRange: [+lo.toFixed(4), +hi.toFixed(4)],
  out: outPath,
}))
