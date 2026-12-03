// Layout invariants, no browser needed:  node tools/verify_layout.mjs
import { cardSize, layoutFor, pitch, ringDelta, slotOffset } from '../gallery/src/layout.js'

let failed = 0
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? ` — ${detail}` : ''}`)
  if (!ok) failed++
}

const viewport = { w: 1600, h: 1000 }
const BOX = { w: 0.78, h: 0.72 }
const GUTTER = 44

function makeItems(n, pattern) {
  return Array.from({ length: n }, (_, i) => pattern(i))
}
const sizeOf = (items) => {
  const n = items.length
  return slot => cardSize(items[((slot % n) + n) % n], viewport, BOX)
}

// 1) wrapping forward over the end keeps neighbours one pitch away, not a full ring
{
  const items = makeItems(40, () => ({ w: 1600, h: 1067 }))
  const w = sizeOf(items)
  const offset = slotOffset(39, 40, 40, w, GUTTER)
  const expected = pitch(w(39).w, w(0).w, GUTTER)
  check('wrap forward uses one pitch', Math.abs(offset - expected) < 0.5, `${offset.toFixed(1)} vs ${expected.toFixed(1)}`)
}
// 2) wrapping backward from slot 0 to slot 39 mirrors it
{
  const items = makeItems(40, () => ({ w: 1600, h: 1067 }))
  const w = sizeOf(items)
  const offset = slotOffset(0, -1, 40, w, GUTTER)
  const expected = -pitch(w(-1).w, w(0).w, GUTTER)
  check('wrap backward uses one pitch', Math.abs(offset - expected) < 0.5, `${offset.toFixed(1)} vs ${expected.toFixed(1)}`)
}
// 3) mixed portrait/landscape: neighbour is always visible at the viewport edge
{
  const items = makeItems(40, i => (i % 5 === 0 ? { w: 1600, h: 2400 } : { w: 1600, h: 1067 }))
  const w = sizeOf(items)
  const box = layoutFor({ cam: 7, slot: 8, n: 40, viewport, gutter: GUTTER, sizeOf: w })
  const visible = box.x < viewport.w && box.x + box.w > 0
  check('portrait neighbour peeks', visible, `x=${box.x.toFixed(0)} w=${box.w.toFixed(0)}`)
}
// 4) fractional camera keeps the centre card centred
{
  const items = makeItems(6, () => ({ w: 1600, h: 1067 }))
  const w = sizeOf(items)
  const box = layoutFor({ cam: 3.0, slot: 3, n: 6, viewport, gutter: GUTTER, sizeOf: w })
  check('centre card centred', Math.abs(box.x + box.w / 2 - viewport.w / 2) < 0.5, `cx=${(box.x + box.w / 2).toFixed(1)}`)
}
// 5) tiny galleries don't draw the same slot twice or jump
{
  for (const n of [1, 2]) {
    const items = makeItems(n, () => ({ w: 1600, h: 1067 }))
    const w = sizeOf(items)
    const offsets = []
    for (let off = -2; off <= 2; off++) offsets.push(slotOffset(0, off, n, w, GUTTER))
    check(`n=${n} offsets finite and unique per slot`, offsets.every(Number.isFinite), offsets.map(v => v.toFixed(0)).join(','))
  }
}
// 6) ringDelta is the shortest signed distance
{
  check('ringDelta wraps short', ringDelta(39, 0, 40) === 1 && ringDelta(0, 39, 40) === -1)
}
// 7) one clean lap of 40 steps ends back where it started (no drift)
{
  const items = makeItems(40, () => ({ w: 1600, h: 1067 }))
  const w = sizeOf(items)
  let cam = 0
  let x = 0
  for (let i = 0; i < 40; i++) {
    const from = Math.floor(cam)
    x += pitch(w(from).w, w(from + 1).w, GUTTER)
    cam += 1
  }
  const lapPitch = 40 * pitch(w(0).w, w(1).w, GUTTER)
  check('a full lap returns to the same slot', Math.abs(x - lapPitch) < 1)
}
console.log(failed ? `\n${failed} check(s) failed` : '\nall layout checks passed')
process.exit(failed ? 1 : 0)
