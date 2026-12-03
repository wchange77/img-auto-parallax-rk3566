// Pure layout math — no DOM, no WebGL, so it can be tested in Node.
// A slot is a ring position; the camera is a continuous slot coordinate, so paging
// never accumulates: the ring wraps through the shortest path.

/** Card box for a photo, lettersized into the content area (device px). */
export function cardSize(photo, viewport, box = { w: 0.78, h: 0.72 }) {
  const scale = Math.min((viewport.w * box.w) / photo.w, (viewport.h * box.h) / photo.h)
  return { w: photo.w * scale, h: photo.h * scale }
}

/** Centre-to-centre distance of two neighbouring cards: half of each width + gutter (px). */
export function pitch(aWidth, bWidth, gutter) {
  return (aWidth + bWidth) / 2 + gutter
}

/** Shortest signed slot distance between two slots on a ring of `n` slots. */
export function ringDelta(from, to, n) {
  let d = (to - from) % n
  if (d > n / 2) d -= n
  if (d < -n / 2) d += n
  return d
}

/**
 * Signed x offset (px) of `slot` relative to `base`, walking the SHORT way round the ring
 * (never more than n/2 hops, so crossing 39 -> 0 costs one card, not thirty-nine).
 * `sizeOf(slot)` returns that slot's card size `{ w, h }`.
 */
export function slotOffset(base, slot, n, sizeOf, gutter) {
  const delta = ringDelta(base, slot, n)
  let off = 0
  if (delta >= 0) {
    for (let k = 0; k < delta; k++)
      off += pitch(sizeOf(base + k).w, sizeOf(base + k + 1).w, gutter)
  }
  else {
    for (let k = 0; k < -delta; k++)
      off -= pitch(sizeOf(base - k - 1).w, sizeOf(base - k).w, gutter)
  }
  return off
}

/** How far the camera has moved past `floor(cam)`, in px. */
export function cameraOffset(cam, n, sizeOf, gutter) {
  const base = Math.floor(cam)
  return (cam - base) * pitch(sizeOf(base).w, sizeOf(base + 1).w, gutter)
}

/** Card rectangle (bottom-left origin, device px) and fade for one slot. */
export function layoutFor({ cam, slot, n, viewport, sizeOf, gutter }) {
  const base = Math.floor(cam)
  const cx = viewport.w / 2 + slotOffset(base, slot, n, sizeOf, gutter) - cameraOffset(cam, n, sizeOf, gutter)
  const { w, h } = sizeOf(slot)
  const delta = ringDelta(base, slot, n) - (cam - base)
  return {
    x: cx - w / 2,
    y: (viewport.h - h) / 2,
    w,
    h,
    delta,
    alpha: 1 - smoothstep(0.62, 1.62, Math.abs(delta)) * 0.78,
  }
}

export function smoothstep(a, b, x) {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)))
  return t * t * (3 - 2 * t)
}
