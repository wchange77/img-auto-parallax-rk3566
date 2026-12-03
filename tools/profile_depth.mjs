import * as ort from 'onnxruntime-node'
import { readFileSync } from 'node:fs'
import jpeg from 'jpeg-js'

const model = process.argv[2]
const size = Number(process.argv[3] ?? 518)
const img = jpeg.decode(readFileSync(process.argv[4]), { useTArray: true, formatAsRGBA: true })
const scale = size / Math.max(img.width, img.height)
const snap = v => Math.max(14, Math.round(v * scale / 14) * 14)
const W = snap(img.width), H = snap(img.height)
const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]
const data = new Float32Array(3 * W * H)
for (let c = 0; c < 3; c++) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
  const sx = Math.min(img.width - 1, Math.round(x * img.width / W))
  const sy = Math.min(img.height - 1, Math.round(y * img.height / H))
  data[c * W * H + y * W + x] = (img.data[(sy * img.width + sx) * 4 + c] / 255 - mean[c]) / std[c]
}
const sess = await ort.InferenceSession.create(model, { executionProviders: ['cpu'], enableProfiling: true, profileFilePrefix: 'out/prof' })
const t = new ort.Tensor('float32', data, [1, 3, H, W])
const names = sess.inputNames
for (let i = 0; i < 3; i++) await sess.run({ [names[0]]: t })
const t0 = performance.now()
await sess.run({ [names[0]]: t })
const ms = performance.now() - t0
console.log(JSON.stringify({ W, H, input: img.width + 'x' + img.height, runMs: +ms.toFixed(1) }))
// per-node profile
const path = await sess.endProfiling()
const ev = JSON.parse(readFileSync(path, 'utf8')).filter(e => e.name === 'model_run' || e.op_name)
const byOp = new Map()
for (const e of ev) {
  if (!e.op_name) continue
  const k = `${e.op_name}`
  const cur = byOp.get(k) ?? { ms: 0, n: 0 }
  cur.ms += Number(e.dur) / 1000
  cur.n += 1
  byOp.set(k, cur)
}
const rows = [...byOp.entries()].sort((a, b) => b[1].ms - a[1].ms).slice(0, 14)
console.log('total(ms)', [...byOp.values()].reduce((s, v) => s + v.ms, 0).toFixed(1))
for (const [k, v] of rows) console.log(k.padEnd(34), v.ms.toFixed(1).padStart(8), 'ms  n=' + v.n)
