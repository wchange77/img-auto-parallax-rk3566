// Minimal WebGL2 helpers — no dependencies, GLSL ES 3.00 (same dialect we target on RK3566/Android).

export const VERT_FULLSCREEN = `#version 300 es
out vec2 vUV;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUV = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`

export function createContext(canvas) {
  const gl = canvas.getContext('webgl2', {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: false,
  })
  if (!gl)
    throw new Error('WebGL2 unavailable')
  // Row order: every texture source is flipped once, when its ImageBitmap is decoded
  // (`imageOrientation: 'flipY'`), so canvas and bitmap uploads agree. Never flip at upload.
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false)
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE)
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
  gl.disable(gl.DEPTH_TEST)
  gl.disable(gl.CULL_FACE)
  return gl
}

function compile(gl, type, source, label) {
  const sh = gl.createShader(type)
  gl.shaderSource(sh, source)
  gl.compileShader(sh)
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh)
    throw new Error(`[${label}] ${log}\n${source.split('\n').map((l, i) => `${i + 1}: ${l}`).join('\n')}`)
  }
  return sh
}

export function createProgram(gl, vertSrc, fragSrc, label = 'program') {
  const vs = compile(gl, gl.VERTEX_SHADER, vertSrc, `${label}.vert`)
  const fs = compile(gl, gl.FRAGMENT_SHADER, fragSrc, `${label}.frag`)
  const prog = gl.createProgram()
  gl.attachShader(prog, vs)
  gl.attachShader(prog, fs)
  gl.linkProgram(prog)
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS))
    throw new Error(`[${label}] link: ${gl.getProgramInfoLog(prog)}`)
  gl.deleteShader(vs)
  gl.deleteShader(fs)

  const uniforms = new Map()
  const missingUniforms = new Set()
  const n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS)
  for (let i = 0; i < n; i++) {
    const info = gl.getActiveUniform(prog, i)
    const name = info.name.replace(/\[0\]$/, '')
    uniforms.set(name, { loc: gl.getUniformLocation(prog, info.name), type: info.type })
  }

  return {
    prog,
    uniforms,
    use() {
      gl.useProgram(prog)
      return this
    },
    set(name, value) {
      const u = uniforms.get(name)
      if (!u) {
        if (!missingUniforms.has(name)) {
          missingUniforms.add(name)
          console.warn(`[${label}] uniform "${name}" not present in the linked program`)
        }
        return this
      }
      const loc = u.loc
      switch (u.type) {
        case gl.FLOAT: gl.uniform1f(loc, value); break
        case gl.FLOAT_VEC2: gl.uniform2fv(loc, value); break
        case gl.FLOAT_VEC3: gl.uniform3fv(loc, value); break
        case gl.FLOAT_VEC4: gl.uniform4fv(loc, value); break
        case gl.INT: case gl.BOOL: case gl.SAMPLER_2D: gl.uniform1i(loc, value); break
        default: gl.uniform1f(loc, value)
      }
      return this
    },
    dispose() { gl.deleteProgram(prog) },
  }
}

export function createTexture(gl, {
  width,
  height,
  internalFormat = gl.RGBA8,
  format = gl.RGBA,
  type = gl.UNSIGNED_BYTE,
  filter = gl.LINEAR,
  data = null,
}) {
  const tex = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D, tex)
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, type, data)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter)
  return tex
}

export function createFramebuffer(gl, texture) {
  const fbo = gl.createFramebuffer()
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0)
  const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE
  gl.bindFramebuffer(gl.FRAMEBUFFER, null)
  if (!ok) throw new Error('framebuffer incomplete')
  return fbo
}

/** Renderable single-channel float format when available, RGBA8 otherwise. */
export function pickNearFormat(gl) {
  if (gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'))
    return { internalFormat: gl.R16F, format: gl.RED, type: gl.HALF_FLOAT, float: true }
  return { internalFormat: gl.RGBA8, format: gl.RGBA, type: gl.UNSIGNED_BYTE, float: false }
}

export function createTarget(gl, width, height, extra = {}) {
  const tex = createTexture(gl, { width, height, ...extra })
  const fbo = createFramebuffer(gl, tex)
  return {
    tex,
    fbo,
    width,
    height,
    dispose() {
      gl.deleteFramebuffer(fbo)
      gl.deleteTexture(tex)
    },
  }
}
