import { FS_JBU, FS_MORPH, FS_SHARPEN, FS_WARP, VERT_CARD } from './shaders.js'
import { VERT_FULLSCREEN, createContext, createProgram, createTexture, createTarget, pickNearFormat } from './webgl.js'

const params = new URLSearchParams(location.search)
const START = Number(params.get('i') ?? 0)
const FORCED_PX = params.get('px') === null ? null : Number(params.get('px'))
const FORCED_PY = params.get('py') === null ? null : Number(params.get('py'))
const FORCED_VIEW = params.get('view') === 'depth'
const START_STRENGTH = Number(params.get('strength') ?? 0.03)
const SHOT = params.get('shot') === '1'
const START_FOCUS = Number(params.get('focus') ?? 0.35)
const HOLE = params.get('hole') === '0' ? 0 : 1
const SNAP = params.get('snap') !== '0'   // occlusion-edge sharpening pass
const JUMP = Number(params.get('jump') ?? 0.08)
const AUTOPLAY = !SHOT && FORCED_PX === null && params.get('auto') !== '0'

// how many photos keep their GPU textures alive (colour + nearness, ~5 MB each at 1240 px)
const MAX_PREPARED = 12
const MAX_TEX = 1600   // clamp on the prepared colour/nearness textures (device px)
const GUTTER = 44    // px between two neighbouring cards
const BOX_W = 0.78
const BOX_H = 0.72

const clamp = (v, a, b) => Math.min(b, Math.max(a, v))
const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1)
  return t * t * (3 - 2 * t)
}
const ringDelta = (i, cam, n) => {
  let d = (i - cam) % n
  if (d > n / 2) d -= n
  if (d < -n / 2) d += n
  return d
}
const wrapIndex = (i, n) => ((i % n) + n) % n

const hud = {
  counter: document.getElementById('counter'),
  meta: document.getElementById('meta'),
  fps: document.getElementById('fps'),
}

class Gallery {
  constructor(canvas, items) {
    this.canvas = canvas
    this.gl = createContext(canvas)
    this.nearFormat = pickNearFormat(this.gl)
    this.items = items.map(it => ({ ...it, state: 'idle', colorTex: null, near: null, lastUsed: 0 }))
    this.n = this.items.length

    this.index = wrapIndex(START, this.n)
    this.cam = this.index
    this.target = this.index
    this.pointer = { x: 0, y: 0 }
    this.pointerTarget = { x: 0, y: 0 }
    this.mouse = { x: 0.5, y: 0.5, active: false }
    this.strength = START_STRENGTH
    this.focus = START_FOCUS
    this.hole = HOLE
    this.snap = SNAP
    this.jump = JUMP
    this.view = FORCED_VIEW ? 1 : 0
    this.auto = AUTOPLAY
    this.autoTimer = 0
    this.time = 0
    this.fpsAvg = 60
    this.prepQueue = []
    this.ready = 0

    document.body.dataset.stage = 'ctor'
    this.initGL()
    document.body.dataset.stage = 'gl-ok'
    this.bindInput()
    this.resize()

    this.prev = performance.now()
    if (SHOT) {
      // deterministic frame for headless screenshots: wait for the target photo, then render once
      this.pointer = { x: FORCED_PX ?? 0, y: FORCED_PY ?? 0 }
      this.pointerTarget = { ...this.pointer }
      this.strength = START_STRENGTH
    this.focus = START_FOCUS
    this.hole = HOLE
    this.snap = SNAP
    this.jump = JUMP
      this.bootShot()
    }
    else {
      requestAnimationFrame(t => this.frame(t))
    }
  }

  initGL() {
    const gl = this.gl
    this.progs = {
      jbu: createProgram(gl, VERT_FULLSCREEN, FS_JBU, 'jbu'),
      morph: createProgram(gl, VERT_FULLSCREEN, FS_MORPH, 'morph'),
      sharpen: createProgram(gl, VERT_FULLSCREEN, FS_SHARPEN, 'sharpen'),
      warp: createProgram(gl, VERT_CARD, FS_WARP, 'warp'),
    }
    this.vao = gl.createVertexArray()
    gl.disable(gl.DEPTH_TEST)
    gl.disable(gl.CULL_FACE)
    gl.clearColor(0.043, 0.047, 0.055, 1)
    hud.meta.textContent = `${this.n} 张 · 深度预计算 518px · ${this.nearFormat.float ? 'R16F' : 'RGBA8'} 近景图 · WebGL2`
  }

  bindInput() {
    window.addEventListener('resize', () => this.resize())
    window.addEventListener('pointermove', (e) => {
      this.mouse.x = e.clientX / window.innerWidth
      this.mouse.y = e.clientY / window.innerHeight
      this.mouse.active = true
      if (FORCED_PX !== null) return
      this.pointerTarget.x = clamp((this.mouse.x * 2 - 1) * 0.9, -1, 1)
      this.pointerTarget.y = clamp((1 - this.mouse.y * 2) * 0.9, -1, 1)
    })
    window.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault()
        this.auto = false
        this.target += e.key === 'ArrowRight' ? 1 : -1
        this.kick(e.key === 'ArrowRight' ? 1 : -1)
      }
      else if (e.key === ' ') {
        e.preventDefault()
        this.auto = !this.auto
        this.autoTimer = 0
      }
      else if (e.key === 'd' || e.key === 'D') {
        this.view = this.view > 0.5 ? 0 : 1
      }
      else if (e.key === ']' || e.key === '[') {
        this.strength = clamp(this.strength * (e.key === ']' ? 1.15 : 1 / 1.15), 0.005, 0.2)
      }
    })
    window.addEventListener('wheel', (e) => {
      if (Math.abs(e.deltaY) < 12 && Math.abs(e.deltaX) < 12) return
      const dir = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? Math.sign(e.deltaX) : Math.sign(e.deltaY)
      this.auto = false
      this.target += dir
      this.kick(dir)
    }, { passive: true })
  }

  kick(dir) {
    // a shove in the travel direction, so paging itself shows the parallax
    this.pointerTarget.x = clamp(this.pointerTarget.x + dir * 0.55, -1, 1)
    this.pointer.x = clamp(this.pointer.x + dir * 0.35, -1, 1)
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const w = Math.round(this.canvas.clientWidth * dpr)
    const h = Math.round(this.canvas.clientHeight * dpr)
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w
      this.canvas.height = h
    }
    this.W = w
    this.H = h
  }

  /* ---------- asset loading ---------- */

  async load(i) {
    const it = this.items[i]
    if (it.state !== 'idle') return
    it.state = 'loading'
    try {
      document.body.dataset.loading = it.name
      const [photo, depth] = await Promise.all([bitmap(it.photo), bitmap(it.depth)])
      document.body.dataset.loaded = String(Number(document.body.dataset.loaded || 0) + 1)
      it.photoBmp = photo
      it.depthBmp = depth
      it.state = 'assets'
      // prepare at the size the card is actually drawn: 1 texel = 1 device pixel,
      // so the warp samples without minification aliasing (that aliasing reads as hatching)
      const disp = this.cardSize(it)
      it.tw = Math.max(2, Math.min(MAX_TEX, Math.round(disp.w), it.w))
      it.th = Math.max(2, Math.min(MAX_TEX, Math.round(disp.h), it.h))
      this.prepQueue.push(i)
    }
    catch (err) {
      it.state = 'idle'
      console.warn('load failed', it.photo, err)
    }
  }

  requestNearby(center, radius = 3) {
    const order = [center]
    for (let k = 1; k <= radius; k++) order.push(center + k, center - k)
    for (const i of order) this.load(wrapIndex(i, this.n))
  }

  /* ---------- GPU prep: depth -> nearness, exactly like the WebGPU compute chain ---------- */

  makeColorTexture(it) {
    const gl = this.gl
    const c = new OffscreenCanvas(it.tw, it.th)
    const ctx = c.getContext('2d')
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(it.photoBmp, 0, 0, it.tw, it.th)
    const tex = createTexture(gl, { width: it.tw, height: it.th })
    gl.bindTexture(gl.TEXTURE_2D, tex)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, c)
    return tex
  }

  makeDepthTexture(it) {
    const gl = this.gl
    const tex = createTexture(gl, { width: it.dw, height: it.dh })
    gl.bindTexture(gl.TEXTURE_2D, tex)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, it.depthBmp)
    return tex
  }

  pass(prog, target, textures, uniforms) {
    const gl = this.gl
    gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fbo : null)
    gl.viewport(0, 0, target ? target.width : this.W, target ? target.height : this.H)
    gl.disable(gl.SCISSOR_TEST)
    prog.use()
    let unit = 0
    for (const [name, tex] of textures) {
      gl.activeTexture(gl.TEXTURE0 + unit)
      gl.bindTexture(gl.TEXTURE_2D, tex)
      prog.set(name, unit)
      unit++
    }
    for (const [k, v] of Object.entries(uniforms)) prog.set(k, v)
    gl.bindVertexArray(this.vao)
    gl.drawArrays(gl.TRIANGLES, 0, 3)
  }

  prepare(i) {
    const gl = this.gl
    const it = this.items[i]
    if (it.state !== 'assets') return
    const TW = it.tw
    const TH = it.th
    const color = this.makeColorTexture(it)
    const depth = this.makeDepthTexture(it)
    const near = createTarget(gl, TW, TH, this.nearFormat)
    this.pass(this.progs.jbu, near, [['uLow', depth], ['uColor', color]], {
      uLowSize: [it.dw, it.dh],
      uHighSize: [TW, TH],
    })
    const radius = clamp(Math.round(Math.max(TW, TH) / 512), 1, 8)
    const grow = clamp(Math.round(Math.max(TW, TH) / 768), 1, 4)
    const a = createTarget(gl, TW, TH, this.nearFormat)
    const b = createTarget(gl, TW, TH, this.nearFormat)
    this.pass(this.progs.morph, a, [['uSrc', near.tex]], { uSize: [TW, TH], uRadius: radius, uMode: 0 })
    this.pass(this.progs.morph, b, [['uSrc', a.tex]], { uSize: [TW, TH], uRadius: radius, uMode: 1 })
    const out = createTarget(gl, TW, TH, this.nearFormat)
    if (this.snap)
      this.pass(this.progs.sharpen, out, [['uNear', near.tex], ['uClosed', b.tex]], { uSize: [TW, TH], uGrow: grow })
    else
      this.pass(this.progs.morph, out, [['uSrc', b.tex]], { uSize: [TW, TH], uRadius: 1, uMode: 0 })
    a.dispose()
    b.dispose()
    near.dispose()
    gl.deleteTexture(depth)
    it.colorTex = color
    it.near = out
    it.state = 'ready'
    it.lastUsed = this.time
    this.ready++
    this.evict()
  }

  evict() {
    const live = this.items.filter(it => it.state === 'ready')
    if (live.length <= MAX_PREPARED) return
    live.sort((a, b) => a.lastUsed - b.lastUsed)
    for (const it of live) {
      if (live.length <= MAX_PREPARED) break
      const i = this.items.indexOf(it)
      if (Math.abs(ringDelta(i, this.cam, this.n)) < 1.5) continue
      this.gl.deleteTexture(it.colorTex)
      it.near.dispose()
      it.colorTex = null
      it.near = null
      it.state = 'assets'
      it.photoBmp = it.photoBmp // keep decoded bitmap, cheap to re-upload
      live.pop()
      this.ready--
    }
  }

  processQueue(budget) {
    for (let k = 0; k < budget && this.prepQueue.length; k++) {
      const i = this.prepQueue.shift()
      if (this.items[i].state === 'assets') this.prepare(i)
    }
  }

  /* ---------- layout + render ---------- */

  cardSize(it) {
    const s = Math.min((this.W * BOX_W) / it.w, (this.H * BOX_H) / it.h)
    return { w: it.w * s, h: it.h * s }
  }

  // Distance between two neighbouring slots: half of each card plus a fixed gutter, so a
  // neighbour always peeks by the same number of pixels no matter how wide the photos are.
  pitch(a, b) {
    return (this.cardSize(this.items[a]).w + this.cardSize(this.items[b]).w) / 2 + GUTTER
  }

  // Signed x of card i's slot centre relative to the camera slot, walking the ring.
  slotOffset(base, i) {
    let off = 0
    if (i > base) {
      for (let k = base; k < i; k++) off += this.pitch(wrapIndex(k, this.n), wrapIndex(k + 1, this.n))
    }
    else {
      for (let k = i; k < base; k++) off -= this.pitch(wrapIndex(k, this.n), wrapIndex(k + 1, this.n))
    }
    return off
  }

  cameraOffset() {
    const base = Math.floor(this.cam)
    const frac = this.cam - base
    return frac * this.pitch(wrapIndex(base, this.n), wrapIndex(base + 1, this.n))
  }

  layout(i, delta) {
    const it = this.items[i]
    const { w: cw, h: ch } = this.cardSize(it)
    const base = Math.floor(this.cam)
    const cx = this.W / 2 + this.slotOffset(base, i) - this.cameraOffset()
    return {
      x: cx - cw / 2,
      y: (this.H - ch) / 2,
      w: cw,
      h: ch,
      alpha: 1 - smoothstep(0.62, 1.62, Math.abs(delta)) * 0.78,
    }
  }

  render() {
    const gl = this.gl
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.viewport(0, 0, this.W, this.H)
    gl.clear(gl.COLOR_BUFFER_BIT)

    const visible = []
    for (let off = -2; off <= 2; off++) {
      const i = wrapIndex(this.index + off, this.n)
      visible.push({ i, delta: ringDelta(i, this.cam, this.n) })
    }
    visible.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta))

    gl.enable(gl.BLEND)
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
    gl.enable(gl.SCISSOR_TEST)

    const prog = this.progs.warp
    for (const { i, delta } of visible) {
      const it = this.items[i]
      if (!it.colorTex) continue
      const box = this.layout(i, delta)
      if (box.alpha <= 0.01 || box.x > this.W || box.x + box.w < 0) continue
      gl.scissor(Math.floor(box.x), Math.floor(box.y), Math.ceil(box.w), Math.ceil(box.h))
      prog.use()
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, it.colorTex)
      prog.set('uColor', 0)
      gl.activeTexture(gl.TEXTURE1)
      gl.bindTexture(gl.TEXTURE_2D, it.near ? it.near.tex : it.colorTex)
      prog.set('uNear', 1)
      prog.set('uTexSize', [it.tw, it.th])
      prog.set('uPointer', [this.pointer.x, this.pointer.y])
      prog.set('uStrength', this.strength * (1 - Math.min(0.6, Math.abs(delta) * 0.35)))
      prog.set('uFocus', this.focus)
      prog.set('uHole', this.hole)
      prog.set('uJump', this.jump)
      prog.set('uHasDepth', it.near ? 1 : 0)
      prog.set('uAlpha', box.alpha)
      prog.set('uView', this.view)
      prog.set('uEdge', 1.0)
      prog.set('uCardPos', [box.x, box.y])
      prog.set('uCardSize', [box.w, box.h])
      prog.set('uViewport', [this.W, this.H])
      gl.bindVertexArray(this.vao)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
      it.lastUsed = this.time
    }
    gl.disable(gl.SCISSOR_TEST)
  }

  frame(now) {
    const dt = Math.min(0.05, (now - this.prev) / 1000)
    this.prev = now
    this.time += dt
    this.fpsAvg += (1 / Math.max(dt, 1e-3) - this.fpsAvg) * 0.08

    const k = 1 - Math.exp(-dt * 6.5)
    this.cam += (this.target - this.cam) * k
    if (Math.abs(this.target - this.cam) < 1e-4) this.cam = this.target

    if (FORCED_PX === null) {
      const sway = { x: Math.sin(this.time * 0.31) * 0.28, y: Math.sin(this.time * 0.19 + 1.7) * 0.22 }
      this.pointerTarget.x = clamp(this.pointerTarget.x * 0.96 + (this.mouse.active ? 0 : sway.x) * 0.04, -1, 1)
      if (!this.mouse.active) this.pointerTarget.y = clamp(this.pointerTarget.y * 0.96 + sway.y * 0.04, -1, 1)
    }
    const kp = 1 - Math.exp(-dt * 3.2)
    this.pointer.x += (this.pointerTarget.x - this.pointer.x) * kp
    this.pointer.y += (this.pointerTarget.y - this.pointer.y) * kp

    if (this.auto) {
      this.autoTimer += dt
      if (this.autoTimer > 2.6) {
        this.autoTimer = 0
        this.target += 1
        this.kick(0.7)
      }
    }

    const idx = wrapIndex(Math.round(this.cam), this.n)
    this.index = idx
    this.requestNearby(idx, 2)
    this.processQueue(2)
    this.render()

    this.updateHud()
    requestAnimationFrame(t => this.frame(t))
  }

  async bootShot() {
    const i = this.index
    this.cam = i
    this.target = i
    await Promise.all([
      this.load(i),
      this.load(wrapIndex(i + 1, this.n)),
      this.load(wrapIndex(i - 1, this.n)),
    ])
    // prepare the target photo (and its neighbours) without the animation loop
    const deadline = performance.now() + 20000
    while (this.items[i].state !== 'ready' && performance.now() < deadline) {
      this.time += 0.05
      this.processQueue(2)
      if (this.items[i].state !== 'ready') await new Promise(r => setTimeout(r, 25))
    }
    this.processQueue(4)
    this.updateHud()
    this.render()
    document.title = `ready · ${this.items[i].name} · ${this.items[i].state}`
  }

  updateHud() {
    const idx = this.index
    const cur = this.items[idx]
    hud.counter.textContent = `${idx + 1} / ${this.n}`
    hud.fps.textContent = `${Math.round(this.fpsAvg)} fps · ${(this.strength * 100).toFixed(1)}% 视差${this.view > 0.5 ? ' · 深度视图' : ''}${this.auto ? ' · 自动' : ''}`
    if (cur) document.body.dataset.photo = cur.name
  }
}

async function bitmap(url) {
  const res = await fetch(url, { cache: 'force-cache' })
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`)
  return createImageBitmap(await res.blob())
}

async function main() {
  const canvas = document.getElementById('stage')
  const manifest = await (await fetch('manifest.json')).json()
  document.body.dataset.stage = 'manifest'
  const gallery = new Gallery(canvas, manifest.items)
  document.body.dataset.stage = 'started'
  window.__gallery = gallery
}

main().catch((err) => {
  console.error(err)
  const el = document.createElement('pre')
  el.style.cssText = 'position:fixed;inset:auto 24px 24px 24px;color:#f88;font:12px ui-monospace,monospace;white-space:pre-wrap;z-index:9'
  el.textContent = String(err && err.stack || err)
  document.body.appendChild(el)
})
