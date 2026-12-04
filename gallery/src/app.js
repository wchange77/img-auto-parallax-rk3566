import { FS_JBU, FS_MORPH, FS_SHARPEN, FS_WARP, VERT_CARD } from './shaders.js'
import { VERT_FULLSCREEN, createContext, createProgram, createTexture, createTarget, pickNearFormat } from './webgl.js'
import { cardSize, layoutFor, ringDelta } from './layout.js'

/* ------------------------------------------------------------------ config */

const params = new URLSearchParams(location.search)
const num = (name, dflt) => {
  const raw = params.get(name)
  if (raw === null || raw === '')
    return dflt
  const v = Number(raw)
  return Number.isFinite(v) ? v : dflt
}

const SHOT = params.get('shot') === '1'
const DIAG = params.get('diag') === '1' || SHOT
const FORCED_PX = params.get('px') === null ? null : num('px', 0)
const FORCED_PY = params.get('py') === null ? null : num('py', 0)
const START_STRENGTH = num('strength', 0.04)
const START_FOCUS = num('focus', 0.0)   // 0 = the farthest pixel barely moves: objects move, background stays
const START_JUMP = num('jump', 0.08)
const HOLE = params.get('hole') !== '0'
const SNAP = params.get('snap') !== '0'
// which depth set to drive the warp: 'da' (Depth Anything V2 Small, default),
// 'zip' (ZipDepth npu 448x256) or 'zip-unfold' (ZipDepth base 512x288)
const DEPTH_SET = params.get('depth') ?? 'da'
// ?warp=mlbw swaps the ray-march hole filling for the learned two-layer shift map
// mlbw is the default: same 60 fps, and it stops the "ghost behind the subject" smear.
// ?warp=march falls back to the ray-march estimate; a failed model load falls back too.
// Displacement is always depth-driven (like upstream parallax.wgsl). `fill` picks what to
// put in the pixels the motion revealed: the mlbw student (default) or the old heuristic.
const WARP_MODE = params.get('fill') === 'march' || params.get('warp') === 'march' ? 'march' : 'mlbw'
const SHIFT_SCALE = num('mscale', 0.35)
const RAIL_ON = params.get('rail') !== '0'   // right-hand strip with all 40 photos

const MAX_PREPARED = 12 // cards keeping colour + nearness textures on the GPU
const MAX_BITMAPS = 18 // decoded ImageBitmaps kept for re-preparing
const MAX_TEX = 1600 // clamp for the prepared textures (device px)
const GUTTER = 44 // px between neighbouring cards
const BOX = { w: 0.78, h: 0.72 }
const AUTOPLAY_MS = 2600

const clamp = (v, a, b) => Math.min(b, Math.max(a, v))
const wrapIndex = (i, n) => ((i % n) + n) % n

/* ------------------------------------------------------------ error surface */

function surfaceError(label, err) {
  const text = `${label}: ${(err && err.stack) || err}`
  console.error(text)
  let el = document.getElementById('errbox')
  if (!el) {
    el = document.createElement('pre')
    el.id = 'errbox'
    el.style.cssText = 'position:fixed;left:16px;right:16px;top:56px;z-index:99;margin:0;padding:12px;'
      + 'background:rgba(120,0,0,.88);color:#fff;font:12px/1.45 ui-monospace,monospace;white-space:pre-wrap;border-radius:8px'
    document.body.appendChild(el)
  }
  el.textContent = `${el.textContent}${text}\n`
  document.body.dataset.state = 'error'
}

window.addEventListener('error', e => surfaceError('error', e.error || e.message))
window.addEventListener('unhandledrejection', e => surfaceError('rejection', e.reason))

const hud = {
  counter: document.getElementById('counter'),
  meta: document.getElementById('meta'),
  fps: document.getElementById('fps'),
}

// file:// (the bundled APK) has no fetch() for local files, so fall back to XHR there.
const IS_FILE = location.protocol === 'file:'

function readBlob(url) {
  if (!IS_FILE)
    return fetch(url).then((res) => {
      if (!res.ok)
        throw new Error(`${url}: HTTP ${res.status}`)
      return res.blob()
    })
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('GET', url)
    xhr.responseType = 'arraybuffer'
    xhr.onload = () => {
      if (xhr.status === 0 || xhr.status === 200)
        resolve(new Blob([xhr.response]))
      else reject(new Error(`${url}: XHR ${xhr.status}`))
    }
    xhr.onerror = () => reject(new Error(`${url}: XHR failed`))
    xhr.send()
  })
}

function readJson(url) {
  if (!IS_FILE)
    return fetch(url).then(res => res.json())
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('GET', url)
    xhr.responseType = 'json'
    xhr.onload = () => (xhr.status === 0 || xhr.status === 200) ? resolve(xhr.response) : reject(new Error(`${url}: XHR ${xhr.status}`))
    xhr.onerror = () => reject(new Error(`${url}: XHR failed`))
    xhr.send()
  })
}

async function loadBitmap(url) {
  const blob = await readBlob(url)
  // One convention for every texture source: decode unflipped (image space, row 0 = top of
  // the picture), upload unflipped, and let the warp shader do the single GL-style flip.
  // Mixing a flipped photo with an unflipped depth map is what made them look upside down
  // relative to each other.
  return createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' })
}

/* -------------------------------------------------------------------- gallery */

class Gallery {
  constructor(canvas, items) {
    this.canvas = canvas
    this.items = items.map(it => ({
      ...it,
      colorTex: null,
      near: null,
      texW: 0,
      texH: 0,
      photoBmp: null,
      depthBmp: null,
      assetsReady: false,   // both attempts finished: only then may prepare() run
      depthMissing: false,
      loading: false,
      preparing: false,
      fails: 0,
      lastUsed: 0,
    }))
    this.n = this.items.length
    this.index = clamp(Math.round(num('i', 0)), 0, Math.max(0, this.n - 1))
    this.cam = this.index
    this.target = this.index
    this.pointer = { x: 0, y: 0 }
    this.pointerTarget = { x: 0, y: 0 }
    this.mouse = { x: 0.5, y: 0.5, active: false }
    this.strength = START_STRENGTH
    this.focus = START_FOCUS
    this.jump = START_JUMP
    this.hole = HOLE
    this.snap = SNAP
    this.view = params.get('view') === 'depth' ? 1 : 0
    // advance only when asked: autoplay is opt-in (?auto=1 or the space bar)
    this.auto = params.get('auto') === '1'
    this.autoTimer = 0
    this.time = 0
    this.frames = 0
    this.fps = 60
    this.prepQueue = new Set()
    this.budget = 1
    this.diag = null
    this.bench = { seconds: num('bench', 0), samples: [] }
    this.shiftReady = false
    this.railW = 0

    document.body.dataset.state = 'boot'
    this.gl = createContext(canvas)
    this.nearFormat = pickNearFormat(this.gl)
    this.initGL()
    this.bindInput()
    this.buildRail()
    this.resize()
    if (DIAG)
      this.initDiag()
    document.body.dataset.state = 'running'

    if (SHOT) {
      this.pointer = { x: FORCED_PX ?? 0, y: FORCED_PY ?? 0 }
      this.pointerTarget = { ...this.pointer }
      this.bootShot()
    }
    else {
      this.prev = performance.now()
      requestAnimationFrame(t => this.frame(t))
    }
  }

  /* ------------------------------------------------------------------- setup */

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
    const depthLabel = DEPTH_SET === 'da' ? 'DA-V2-S 518' : DEPTH_SET === 'zip' ? 'ZipDepth 448×256' : 'ZipDepth 512×288'
    hud.meta.textContent = `${this.n} 张 · ${depthLabel} · ${this.nearFormat.float ? 'R16F' : 'RGBA8'} · ${gl.getParameter(gl.VERSION)}`
  }

  bindInput() {
    window.addEventListener('resize', () => this.resize())
    window.addEventListener('pointermove', (e) => {
      this.mouse.x = e.clientX / window.innerWidth
      this.mouse.y = e.clientY / window.innerHeight
      this.mouse.active = true
      if (FORCED_PX !== null)
        return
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
    // touch / mouse: tap the left or right third of the screen to step (works on the board
    // where there is no keyboard and the only input is a remote or a finger)
    window.addEventListener('pointerup', (e) => {
      if (e.pointerType === 'mouse')
        return
      const x = e.clientX / window.innerWidth
      if (x < 0.33)
        this.step(-1)
      else if (x > 0.67)
        this.step(1)
    })
    window.addEventListener('wheel', (e) => {
      if (Math.abs(e.deltaY) < 12 && Math.abs(e.deltaX) < 12)
        return
      const dir = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? Math.sign(e.deltaX) : Math.sign(e.deltaY)
      this.auto = false
      this.target += dir
      this.kick(dir)
    }, { passive: true })
  }

  /** Advance by `dir` cards. Exposed so the Android shell can drive it from DPAD keys. */
  step(dir) {
    this.auto = false
    this.target += dir
    this.kick(dir)
    return this.index
  }

  /** Toggle the nearness debug view (mapped to DPAD centre on the board). */
  toggleDepth() {
    this.view = this.view > 0.5 ? 0 : 1
    return this.view
  }

  kick(dir) {
    this.pointerTarget.x = clamp(this.pointerTarget.x + dir * 0.55, -1, 1)
    this.pointer.x = clamp(this.pointer.x + dir * 0.35, -1, 1)
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr))
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr))
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w
      this.canvas.height = h
      // textures were prepared for the old card size: let them re-prepare lazily
      if (this.scaleRatio(w) > 1.25)
        this.invalidateTextures()
    }
    this.W = w
    this.H = h
  }

  scaleRatio(w) {
    return this.W ? Math.max(w / this.W, this.W / w) : 1
  }

  invalidateTextures() {
    for (const it of this.items) {
      if (it.state === 'ready' && it.texW) {
        this.dropTextures(it)
        it.state = it.photoBmp ? 'assets' : 'idle'
        if (it.photoBmp)
          this.prepQueue.add(this.items.indexOf(it))
      }
    }
  }

  /* ------------------------------------------------------------------ rail */

  buildRail() {
    this.railEl = document.getElementById('rail')
    if (!RAIL_ON || !this.railEl) {
      this.railEl = null
      return
    }
    const frag = document.createDocumentFragment()
    this.railButtons = this.items.map((it, i) => {
      const b = document.createElement('button')
      b.title = `${i + 1}. ${it.name}`
      const img = document.createElement('img')
      img.src = `thumbs/${it.name}.jpg`
      img.alt = it.name
      img.loading = 'lazy'
      img.decoding = 'async'
      const num2 = document.createElement('span')
      num2.textContent = String(i + 1)
      b.append(img, num2)
      b.addEventListener('click', () => this.jumpTo(i))
      frag.appendChild(b)
      return b
    })
    this.railEl.appendChild(frag)
    this.railW = this.railEl.getBoundingClientRect().width || 128
    window.addEventListener('keydown', (e) => {
      if (e.key === 't' || e.key === 'T') {
        this.railEl.classList.toggle('hidden')
        this.railW = this.railEl.classList.contains('hidden') ? 0 : (this.railEl.getBoundingClientRect().width || 128)
        this.resize()
      }
    })
  }

  jumpTo(i) {
    const n = this.n
    let d = (i - this.index) % n
    if (d > n / 2) d -= n
    if (d < -n / 2) d += n
    this.auto = false
    this.target += d
    this.kick(Math.sign(d) || 1)
  }

  markRail() {
    if (!this.railButtons || this.railMarked === this.index)
      return
    this.railMarked = this.index
    for (let i = 0; i < this.railButtons.length; i++)
      this.railButtons[i].classList.toggle('active', i === this.index)
    const active = this.railButtons[this.index]
    if (active && this.railEl)
      active.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }

  /* ------------------------------------------------------------- viewport math */

  /** Canvas width available to the cards (the rail sits on the right). */
  viewW() {
    return Math.max(200, this.W - (this.railW ? this.railW * Math.min(window.devicePixelRatio || 1, 2) : 0))
  }

  sizeOf(slot) {
    const it = this.items[wrapIndex(slot, this.n)]
    return cardSize(it, { w: this.viewW(), h: this.H }, BOX)
  }

  layout(slot) {
    return layoutFor({
      cam: this.cam,
      slot,
      n: this.n,
      viewport: { w: this.viewW(), h: this.H },
      gutter: GUTTER,
      sizeOf: s => this.sizeOf(s),
    })
  }

  /* ----------------------------------------------------------- asset lifecycle */

  request(slot, radius = 2) {
    const centre = wrapIndex(Math.round(this.cam), this.n)
    const order = [centre]
    for (let k = 1; k <= radius; k++)
      order.push(centre + k, centre - k)
    for (const s of order) {
      const i = wrapIndex(s, this.n)
      const it = this.items[i]
      if (it.fails >= 2)
        continue
      if (it.colorTex) {
        it.lastUsed = this.time
        continue
      }
      if (it.assetsReady) {
        this.prepQueue.add(i)
        continue
      }
      this.download(i)
    }
  }

  async download(i) {
    const it = this.items[i]
    if (it.loading || it.photoBmp || it.fails >= 2)
      return
    it.loading = true
    try {
      it.photoBmp = await loadBitmap(it.photo)
      const depthPath = (DEPTH_SET !== 'da' && it[`depth-${DEPTH_SET}`]) || it.depth
      try {
        it.depthBmp = await loadBitmap(depthPath)
      }
      catch (err) {
        it.depthMissing = true
        console.warn(`depth missing for ${it.name}: ${err.message}`)
      }
      if (it.shift) {
        try {
          it.shiftBmp = await loadBitmap(it.shift)
        }
        catch (err) {
          console.warn(`shift map missing for ${it.name}: ${err.message}`)
        }
      }
      it.assetsReady = true
      this.prepQueue.add(i)
    }
    catch (err) {
      it.fails += 1
      console.warn(`photo failed (${it.fails}) ${it.photo}: ${err.message}`)
    }
    finally {
      it.loading = false
    }
  }

  async prepare(i) {
    const it = this.items[i]
    if (it.preparing || it.colorTex || !it.assetsReady || !it.photoBmp)
      return
    it.preparing = true
    const gl = this.gl
    const temps = []
    try {
      const { w: cw, h: ch } = cardSize(it, { w: this.W, h: this.H }, BOX)
      const TW = Math.max(2, Math.round(Math.min(MAX_TEX, cw, it.w)))
      const TH = Math.max(2, Math.round(Math.min(MAX_TEX, ch, it.h)))
      const color = this.makeColourTexture(it.photoBmp, TW, TH)
      let near = null
      if (it.depthBmp) {
        const depth = this.makeDepthTexture(it.depthBmp)
        temps.push(depth)
        near = this.buildNearness(it, depth, color, TW, TH, temps)
      }
      if (it.shiftBmp && WARP_MODE === 'mlbw')
        it.shiftTex = createTexture(gl, { width: it.shiftBmp.width, height: it.shiftBmp.height, data: it.shiftBmp })
      it.colorTex = color
      it.near = near
      it.texW = TW
      it.texH = TH
      it.state = 'ready'
      it.lastUsed = this.time
      document.body.dataset.prepared = String(this.items.filter(x => x.state === 'ready').length)
    }
    catch (err) {
      it.state = it.photoBmp ? 'assets' : 'idle'
      surfaceError('prepare', err)
    }
    finally {
      for (const t of temps) t.dispose ? t.dispose() : gl.deleteTexture(t)
      it.preparing = false
      this.evict()
    }
  }

  // Row order: photos, depth maps and shift maps are ALL flipped once at decode time
  // (loadBitmap, imageOrientation: 'flipY') and uploaded as-is. Uploading the resized
  // canvas directly keeps them in that same order — flipping again here (an earlier bug)
  // left the photo upside down relative to its depth map, so the warp moved the wrong
  // parts of the picture.
  makeColourTexture(bmp, tw, th) {
    const gl = this.gl
    const canvas = document.createElement('canvas')
    canvas.width = tw
    canvas.height = th
    const ctx = canvas.getContext('2d')
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(bmp, 0, 0, tw, th)
    return createTexture(gl, { width: tw, height: th, data: canvas })
  }

  makeDepthTexture(bmp) {
    return createTexture(this.gl, { width: bmp.width, height: bmp.height, data: bmp })
  }

  buildNearness(it, depthTex, colourTex, TW, TH, temps) {
    const gl = this.gl
    const fmt = this.nearFormat
    const near = createTarget(gl, TW, TH, fmt)
    temps.push(near)
    this.pass(this.progs.jbu, near, [['uLow', depthTex], ['uColor', colourTex]], {
      uLowSize: [it.depthBmp.width, it.depthBmp.height],
      uHighSize: [TW, TH],
    })
    const radius = clamp(Math.round(Math.max(TW, TH) / 512), 1, 8)
    const grow = clamp(Math.round(Math.max(TW, TH) / 768), 1, 4)
    const dilated = createTarget(gl, TW, TH, fmt)
    const closed = createTarget(gl, TW, TH, fmt)
    temps.push(dilated)
    this.pass(this.progs.morph, dilated, [['uSrc', near.tex]], { uSize: [TW, TH], uRadius: radius, uMode: 0 })
    // closing runs on the dilated map; the eroded result is what the sharpener consumes
    this.pass(this.progs.morph, closed, [['uSrc', dilated.tex]], { uSize: [TW, TH], uRadius: radius, uMode: 1 })
    if (!this.snap)
      return closed
    const sharp = createTarget(gl, TW, TH, fmt)
    this.pass(this.progs.sharpen, sharp, [['uSrc', closed.tex]], { uSize: [TW, TH], uGrow: grow })
    temps.push(sharp)
    temps.splice(temps.indexOf(closed), 1)
    return sharp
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
    for (const [k, v] of Object.entries(uniforms))
      prog.set(k, v)
    gl.bindVertexArray(this.vao)
    gl.drawArrays(gl.TRIANGLES, 0, 3)
  }

  dropTextures(it) {
    if (it.shiftTex) {
      this.gl.deleteTexture(it.shiftTex)
      it.shiftTex = null
    }
    if (it.colorTex)
      this.gl.deleteTexture(it.colorTex)
    if (it.near)
      it.near.dispose()
    it.colorTex = null
    it.near = null
    it.texW = 0
    it.texH = 0
  }

  dropBitmaps(it) {
    if (it.photoBmp)
      it.photoBmp.close()
    if (it.depthBmp)
      it.depthBmp.close()
    it.photoBmp = null
    it.depthBmp = null
  }

  evict() {
    const live = this.items.filter(it => it.state === 'ready')
    if (live.length > MAX_PREPARED) {
      live.sort((a, b) => a.lastUsed - b.lastUsed)
      let count = live.length
      for (const it of live) {
        if (count <= MAX_PREPARED)
          break
        const slot = this.items.indexOf(it)
        if (Math.abs(ringDelta(wrapIndex(Math.round(this.cam), this.n), slot, this.n)) < 2)
          continue
        this.dropTextures(it)
        it.state = 'assets'
        count--
      }
    }
    const decoded = this.items.filter(it => it.photoBmp)
    if (decoded.length > MAX_BITMAPS) {
      decoded.sort((a, b) => a.lastUsed - b.lastUsed)
      let count = decoded.length
      for (const it of decoded) {
        if (count <= MAX_BITMAPS)
          break
        const slot = this.items.indexOf(it)
        if (it.state === 'ready')
          continue
        if (Math.abs(ringDelta(wrapIndex(Math.round(this.cam), this.n), slot, this.n)) < 2)
          continue
        this.dropBitmaps(it)
        it.state = 'idle'
        count--
      }
    }
  }

  processQueue(budget) {
    for (const i of [...this.prepQueue]) {
      if (budget-- <= 0)
        break
      this.prepQueue.delete(i)
      const it = this.items[i]
      if (it.state === 'ready' || !it.assetsReady)
        continue
      this.prepare(i)
    }
  }

  /* ------------------------------------------------------------------ render */

  render() {
    const gl = this.gl
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.viewport(0, 0, this.W, this.H)
    gl.clear(gl.COLOR_BUFFER_BIT)
    gl.enable(gl.BLEND)
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
    gl.enable(gl.SCISSOR_TEST)

    const base = Math.floor(this.cam)
    const visible = []
    for (let off = -2; off <= 2; off++) {
      const slot = base + off
      const it = this.items[wrapIndex(slot, this.n)]
      if (!it.colorTex)
        continue
      const box = this.layout(slot)
      if (box.alpha <= 0.01 || box.x > this.W || box.x + box.w < 0)
        continue
      visible.push({ it, box })
    }
    visible.sort((a, b) => Math.abs(b.box.delta) - Math.abs(a.box.delta))

    const prog = this.progs.warp
    prog.use()
    prog.set('uPointer', [this.pointer.x, this.pointer.y])
    prog.set('uFocus', this.focus)
    prog.set('uView', this.view)
    prog.set('uHole', this.hole ? 1 : 0)
    prog.set('uJump', this.jump)
    prog.set('uViewport', [this.W, this.H])
    for (const { it, box } of visible) {
      gl.scissor(Math.floor(box.x), Math.floor(box.y), Math.ceil(box.w), Math.ceil(box.h))
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, it.colorTex)
      prog.set('uColor', 0)
      gl.activeTexture(gl.TEXTURE1)
      gl.bindTexture(gl.TEXTURE_2D, it.near ? it.near.tex : it.colorTex)
      prog.set('uNear', 1)
      prog.set('uTexSize', [it.texW, it.texH])
      prog.set('uStrength', this.strength * (1 - Math.min(0.6, Math.abs(box.delta) * 0.35)))
      const useShift = !!it.shiftTex
      gl.activeTexture(gl.TEXTURE2)
      gl.bindTexture(gl.TEXTURE_2D, it.shiftTex || it.colorTex)
      prog.set('uShift', 2)
      prog.set('uHasShift', useShift ? 1 : 0)
      prog.set('uShiftScale', SHIFT_SCALE)
      prog.set('uShiftRange', 64)
      prog.set('uLogitRange', 64)
      prog.set('uHasDepth', it.near ? 1 : 0)
      prog.set('uAlpha', box.alpha)
      prog.set('uCardPos', [box.x, box.y])
      prog.set('uCardSize', [box.w, box.h])
      gl.bindVertexArray(this.vao)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
      it.lastUsed = this.time
    }
    gl.disable(gl.SCISSOR_TEST)
    this.frames++
    this.lastDrawn = visible.length
  }

  /* -------------------------------------------------------------------- loop */

  frame(now) {
    try {
      this.tick(now)
    }
    catch (err) {
      surfaceError('frame', err)
    }
  }

  tick(now) {
    const dt = Math.min(0.25, Math.max(0, (now - this.prev) / 1000))
    this.prev = now
    this.time += dt
    // frame time from the real interval, not from the clamped step
    const instant = dt > 0 ? 1 / dt : 60
    this.fps += (instant - this.fps) * 0.1
    if (this.bench.seconds > 0) {
      this.bench.samples.push(dt * 1000)
      if (this.time > this.bench.seconds)
        this.finishBench()
    }

    const k = 1 - Math.exp(-dt * 6.5)
    this.cam += (this.target - this.cam) * k
    if (Math.abs(this.target - this.cam) < 1e-4)
      this.cam = this.target

    if (FORCED_PX === null) {
      const sway = { x: Math.sin(this.time * 0.31) * 0.28, y: Math.sin(this.time * 0.19 + 1.7) * 0.22 }
      const idle = !this.mouse.active
      this.pointerTarget.x = clamp(this.pointerTarget.x * 0.96 + (idle ? sway.x : 0) * 0.04, -1, 1)
      if (idle)
        this.pointerTarget.y = clamp(this.pointerTarget.y * 0.96 + sway.y * 0.04, -1, 1)
    }
    const kp = 1 - Math.exp(-dt * 3.2)
    this.pointer.x += (this.pointerTarget.x - this.pointer.x) * kp
    this.pointer.y += (this.pointerTarget.y - this.pointer.y) * kp

    if (this.auto) {
      this.autoTimer += dt * 1000
      if (this.autoTimer > AUTOPLAY_MS) {
        this.autoTimer = 0
        this.target += 1
        this.kick(0.7)
      }
    }

    this.index = wrapIndex(Math.round(this.cam), this.n)
    this.request(this.index, 2)
    this.processQueue(this.budget)
    this.render()
    this.markRail()
    this.updateHud()
    this.updateDiag()
    requestAnimationFrame(t => this.frame(t))
  }

  finishBench() {
    const xs = this.bench.samples.slice().sort((a, b) => a - b)
    const q = f => xs[Math.min(xs.length - 1, Math.floor(xs.length * f))]
    const mean = xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length)
    const summary = {
      frames: xs.length,
      p50: +q(0.5).toFixed(2),
      p95: +q(0.95).toFixed(2),
      mean: +mean.toFixed(2),
      fps: +(1000 / mean).toFixed(1),
      canvas: `${this.W}x${this.H}`,
      cards: this.lastDrawn ?? 0,
    }
    this.bench.seconds = 0
    document.body.dataset.bench = JSON.stringify(summary)
    if (!this.diag)
      this.initDiag()
    this.diag.style.font = '18px/1.7 ui-monospace,monospace'
    this.diag.style.background = 'rgba(0,0,0,.86)'
    this.diag.style.left = '40px'
    this.diag.style.bottom = '120px'
    this.diag.textContent = `BENCH ${JSON.stringify(summary, null, 1)}`
    console.log('bench', summary)
  }

  updateHud() {
    const it = this.items[this.index]
    hud.counter.textContent = `${this.index + 1} / ${this.n}`
    hud.fps.textContent = `${Math.round(this.fps)} fps · ${(this.strength * 100).toFixed(1)}% 视差`
      + `${this.view > 0.5 ? ' · 深度' : ''}${this.auto ? ' · 自动' : ''}${it && it.depthMissing ? ' · 无深度' : ''}`
    if (it)
      document.body.dataset.photo = it.name
    if (it && (it.colorTex || it.depthMissing))
      document.body.dataset.state = this.frames > 2 ? 'ready' : 'running'
    this.ready = !!(it && it.colorTex)
  }

  /* ------------------------------------------------------------------ diag */

  initDiag() {
    const el = document.createElement('pre')
    el.id = 'diagbox'
    el.style.cssText = 'position:fixed;left:16px;bottom:64px;z-index:98;margin:0;padding:8px 10px;'
      + 'background:rgba(0,0,0,.62);color:#9ee;font:11px/1.5 ui-monospace,monospace;border-radius:6px;white-space:pre'
    document.body.appendChild(el)
    this.diag = el
    this.glInfo = {
      version: this.gl.getParameter(this.gl.VERSION),
      renderer: this.gl.getParameter(this.gl.RENDERER),
      near: this.nearFormat.float ? 'R16F' : 'RGBA8',
    }
  }

  updateDiag() {
    if (!this.diag || (this.frames & 7) !== 0)
      return
    const counts = { ready: 0, assets: 0, idle: 0, loading: 0 }
    for (const it of this.items) {
      if (it.colorTex)
        counts.ready++
      else if (it.photoBmp)
        counts.assets++
      else if (it.loading)
        counts.loading++
      else counts.idle++
    }
    this.diag.textContent = [
      `renderer ${this.glInfo.renderer}`,
      `gl       ${this.glInfo.version} · near ${this.glInfo.near}`,
      `canvas   ${this.W}x${this.H} dpr ${(window.devicePixelRatio || 1).toFixed(2)}`,
      `cards    ready ${counts.ready} assets ${counts.assets} idle ${counts.idle} loading ${counts.loading}`,
      `queue    ${this.prepQueue.size} · drawn ${this.lastDrawn ?? 0}/frame · fps ${this.fps.toFixed(0)}`,
      `index    ${this.index + 1}/${this.n} · ${this.items[this.index].name}`,
      `warp     ${WARP_MODE} · baked shift ${this.items[this.index].shiftTex ? 'yes' : 'no'}`,
    ].join('\n')
  }

  /* -------------------------------------------------------------- shot mode */

  async bootShot() {
    const slot = this.index
    this.cam = slot
    this.target = slot
    this.request(this.index, 1)
    const deadline = performance.now() + 25000
    while (performance.now() < deadline) {
      this.time += 0.05
      this.processQueue(2)
      await new Promise(r => setTimeout(r, 30))
      const it = this.items[this.index]
      if (it.colorTex) {
        // one more pass so a card actually made it to the framebuffer
        for (let i = 0; i < 2; i++) this.render()
        this.updateHud()
        document.body.dataset.state = 'ready'
        document.title = `ready · ${it.name} · ${it.near ? 'depth' : 'flat'}`
        return
      }
    }
    document.title = `timeout · ${this.items[this.index].name}`
    document.body.dataset.state = 'error'
  }

  status() {
    return {
      state: document.body.dataset.state,
      index: this.index,
      count: this.n,
      photo: this.items[this.index].name,
      hasTexture: !!this.items[this.index].colorTex,
      hasDepth: !!this.items[this.index].near,
      frames: this.frames,
      fps: Math.round(this.fps),
      textures: this.items.filter(i => i.colorTex).length,
      hasShift: !!this.items[this.index].shiftTex,
      mode: WARP_MODE,
    }
  }
}

/* ------------------------------------------------------- fallback (no WebGL2) */

// Plain <img> carousel with the same layout math: the photos stay browsable when the
// WebGL2 context cannot be created (issue #6). No parallax, no depth, just paging.
function domFallback(items) {
  document.body.dataset.state = 'fallback'
  const layer = document.createElement('div')
  layer.style.cssText = 'position:fixed;inset:0;overflow:hidden'
  document.body.appendChild(layer)
  const nodes = items.map((it) => {
    const el = document.createElement('img')
    el.src = it.photo
    el.loading = 'lazy'
    el.decoding = 'async'
    el.style.cssText = 'position:absolute;left:0;top:0;display:none;object-fit:cover;will-change:transform;'
      + 'transition:opacity .25s;border-radius:2px'
    layer.appendChild(el)
    return el
  })
  // layoutFor()/cardSize() take a `{ w, h }` viewport, so keep those names
  const state = { cam: 0, target: 0, w: innerWidth, h: innerHeight, dpr: Math.min(devicePixelRatio || 1, 2) }
  const sizeOf = slot => cardSize(items[wrapIndex(slot, items.length)], state, BOX)
  const base = () => Math.floor(state.cam)
  const place = () => {
    const b0 = base()
    const seen = new Set()
    for (let off = -2; off <= 2; off++) {
      const slot = b0 + off
      const i = wrapIndex(slot, items.length)
      if (seen.has(i))
        continue
      seen.add(i)
      const box = layoutFor({ cam: state.cam, slot, n: items.length, viewport: state, gutter: GUTTER, sizeOf })
      const el = nodes[i]
      el.style.display = box.alpha > 0.02 ? 'block' : 'none'
      el.style.transform = `translate3d(${Math.round(box.x / state.dpr)}px, ${Math.round(box.y / state.dpr)}px, 0)`
      el.style.width = `${Math.round(box.w / state.dpr)}px`
      el.style.height = `${Math.round(box.h / state.dpr)}px`
      el.style.opacity = String(box.alpha)
      el.style.zIndex = String(100 - Math.round(Math.abs(box.delta) * 10))
    }
    for (let i = 0; i < nodes.length; i++) {
      if (!seen.has(i))
        nodes[i].style.display = 'none'
    }
  }
  const tick = () => {
    state.cam += (state.target - state.cam) * 0.12
    if (Math.abs(state.target - state.cam) < 1e-4)
      state.cam = state.target
    place()
    requestAnimationFrame(tick)
  }
  addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault()
      state.target += e.key === 'ArrowRight' ? 1 : -1
    }
  })
  addEventListener('resize', () => {
    state.w = innerWidth
    state.h = innerHeight
    place()
  })
  const hud2 = document.getElementById('meta')
  if (hud2)
    hud2.textContent = `${items.length} 张 · 无 WebGL2，已降级为普通浏览`
  nodes[0].addEventListener('load', () => { document.body.dataset.state = 'ready' }, { once: true })
  requestAnimationFrame(tick)
}

/* ---------------------------------------------------------------- bootstrap */

async function main() {
  const canvas = document.getElementById('stage')
  const manifest = await readJson('manifest.json')
  if (!manifest.items || !manifest.items.length)
    throw new Error('manifest.json has no items')
  if (params.get('nogl') === '1') {   // test hook: exercise the no-WebGL2 fallback
    domFallback(manifest.items)
    return
  }
  let gallery
  try {
    gallery = new Gallery(canvas, manifest.items)
  }
  catch (err) {
    console.warn('WebGL2 unavailable, falling back to a plain image carousel', err)
    surfaceError('webgl-unavailable', err)
    domFallback(manifest.items)
    return
  }
  window.__gallery = gallery
  document.body.dataset.state = 'running'
}

main().catch((err) => {
  surfaceError('main', err)
  document.body.dataset.state = 'error'
})
