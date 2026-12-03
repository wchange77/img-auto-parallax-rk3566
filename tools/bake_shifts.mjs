#!/usr/bin/env node
// Bake the mlbw shift-map student for every gallery photo.
//
// The network is tiny (1.2 MB, 18 convs) but on the board's WebView there is no
// WebAssembly SIMD, so onnxruntime-web cannot run it (WebView 83 / Chromium 83).
// The output only depends on the photo (2 layers of horizontal shift in px @192 wide,
// plus 2 blend logits), so we bake it once here and let the page just sample a texture.
//
//   node tools/bake_shifts.mjs            -> gallery/shifts/<name>.png
//
// Encoding (RGBA8):  R,G = shift  in [-SHIFT_RANGE, SHIFT_RANGE] px @192 wide
//                    B,A = logits in [-LOGIT_RANGE, LOGIT_RANGE]
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { basename, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import * as ort from 'onnxruntime-node'
import jpeg from 'jpeg-js'
import { PNG } from 'pngjs'

const W = 192
const H = 108
export const SHIFT_RANGE = 64
export const LOGIT_RANGE = 64

const ROOT = fileURLToPath(new URL('..', import.meta.url))
const PHOTOS = join(ROOT, 'gallery/photos')
const OUT = join(ROOT, 'gallery/shifts')
mkdirSync(OUT, { recursive: true })

const session = await ort.InferenceSession.create(join(ROOT, 'models/mlbw_dfix_a_192x108.onnx'), {
  executionProviders: ['cpu'],
})
const outName = session.outputNames[0]
const files = readdirSync(PHOTOS).filter(f => /\.jpe?g$/i.test(f)).sort()
let done = 0
const t0 = performance.now()
const stats = { shift: [Infinity, -Infinity], logit: [Infinity, -Infinity] }

for (const f of files) {
  const img = jpeg.decode(readFileSync(join(PHOTOS, f)), { useTArray: true, formatAsRGBA: true })
  const src = new Uint8ClampedArray(W * H * 4)
  for (let y = 0; y < H; y++) {
    const sy = Math.min(img.height - 1, Math.round(y * img.height / H))
    for (let x = 0; x < W; x++) {
      const sx = Math.min(img.width - 1, Math.round(x * img.width / W))
      const s = (sy * img.width + sx) * 4
      const d = (y * W + x) * 4
      src[d] = img.data[s]; src[d + 1] = img.data[s + 1]; src[d + 2] = img.data[s + 2]; src[d + 3] = 255
    }
  }
  const nchw = new Float32Array(3 * W * H)
  for (let i = 0; i < W * H; i++) {
    for (let c = 0; c < 3; c++)
      nchw[c * W * H + i] = src[i * 4 + c] / 255
  }
  const res = await session.run({ x: new ort.Tensor('float32', nchw, [1, 3, H, W]) })
  const d = res[outName].data
  const png = new PNG({ width: W, height: H, colorType: 6, inputColorType: 6 })
  const buf = Buffer.alloc(W * H * 4)
  for (let i = 0; i < W * H; i++) {
    const s0 = d[i]; const s1 = d[H * W + i]
    const l0 = d[2 * H * W + i]; const l1 = d[3 * H * W + i]
    stats.shift[0] = Math.min(stats.shift[0], s0, s1)
    stats.shift[1] = Math.max(stats.shift[1], s0, s1)
    stats.logit[0] = Math.min(stats.logit[0], l0, l1)
    stats.logit[1] = Math.max(stats.logit[1], l0, l1)
    buf[i * 4] = Math.round((Math.max(-SHIFT_RANGE, Math.min(SHIFT_RANGE, s0)) / SHIFT_RANGE * 0.5 + 0.5) * 255)
    buf[i * 4 + 1] = Math.round((Math.max(-SHIFT_RANGE, Math.min(SHIFT_RANGE, s1)) / SHIFT_RANGE * 0.5 + 0.5) * 255)
    buf[i * 4 + 2] = Math.round((Math.max(-LOGIT_RANGE, Math.min(LOGIT_RANGE, l0)) / LOGIT_RANGE * 0.5 + 0.5) * 255)
    buf[i * 4 + 3] = Math.round((Math.max(-LOGIT_RANGE, Math.min(LOGIT_RANGE, l1)) / LOGIT_RANGE * 0.5 + 0.5) * 255)
  }
  png.data = buf
  writeFileSync(join(OUT, basename(f, extname(f)) + '.png'), PNG.sync.write(png))
  done++
}
console.log(`baked ${done} shift maps in ${((performance.now() - t0) / 1000).toFixed(1)}s`)
console.log(`observed ranges — shift ${stats.shift[0].toFixed(1)}..${stats.shift[1].toFixed(1)} px, logit ${stats.logit[0].toFixed(1)}..${stats.logit[1].toFixed(1)}`)
