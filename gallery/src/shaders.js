// GLSL ES 3.00 ports of the imag-auto-parallax WebGPU pipeline.
// Source of truth: packages/img-auto-parallax/src/shaders/*.wgsl (upstream, MIT).
// The math is copied line for line; only the storage model changes
// (storage buffers -> single-channel textures, compute -> fragment passes).

/** 8-bit depth (near = bright) -> 0..1 nearness, colour-guided joint bilateral upsample. */
export const FS_JBU = `#version 300 es
precision highp float;
uniform sampler2D uLow;      // depth map, RGBA8, low res, red channel used
uniform sampler2D uColor;    // photo, RGBA8, high res
uniform vec2 uLowSize;
uniform vec2 uHighSize;
out vec4 outColor;

const int RADIUS = 2;
const float SIGMA_SPACE = 1.0;
const float SIGMA_RANGE = 0.08;

vec3 colourAt(vec2 p) {
  p = clamp(p, vec2(0.5), uHighSize - 0.5);
  return texture(uColor, p / uHighSize).rgb;
}

void main() {
  vec2 hp = gl_FragCoord.xy;
  vec2 scale = uHighSize / uLowSize;
  vec2 q = hp / scale - 0.5;                 // this pixel in low-res texel space
  vec2 base = floor(q);
  vec3 centre = colourAt(hp);
  float sum = 0.0;
  float weight = 0.0;
  for (int dy = -RADIUS; dy <= RADIUS + 1; ++dy) {
    for (int dx = -RADIUS; dx <= RADIUS + 1; ++dx) {
      vec2 j = clamp(base + vec2(float(dx), float(dy)), vec2(0.0), uLowSize - 1.0);
      vec2 d = j - q;
      float ws = exp(-dot(d, d) / (2.0 * SIGMA_SPACE * SIGMA_SPACE));
      vec3 guide = colourAt((j + 0.5) * scale);
      vec3 diff = guide - centre;
      float wr = exp(-dot(diff, diff) / (2.0 * SIGMA_RANGE * SIGMA_RANGE));
      float w = ws * wr + 1e-6;
      sum += texture(uLow, (j + 0.5) / uLowSize).r * w;
      weight += w;
    }
  }
  outColor = vec4(sum / weight, 0.0, 0.0, 1.0);
}`

/** Morphological closing half: mode 0 = dilate (max), mode 1 = erode (min). Disc window. */
export const FS_MORPH = `#version 300 es
precision highp float;
uniform sampler2D uSrc;
uniform vec2 uSize;
uniform int uRadius;
uniform int uMode;
out vec4 outColor;

const int MAXR = 8;

void main() {
  vec2 p = gl_FragCoord.xy;
  float v = texture(uSrc, p / uSize).r;
  int r = clamp(uRadius, 1, MAXR);
  for (int dy = -MAXR; dy <= MAXR; ++dy) {
    if (dy < -r || dy > r) continue;
    for (int dx = -MAXR; dx <= MAXR; ++dx) {
      if (dx < -r || dx > r) continue;
      if (dx * dx + dy * dy > r * r) continue;
      vec2 q = clamp(p + vec2(float(dx), float(dy)), vec2(0.5), uSize - 0.5);
      float n = texture(uSrc, q / uSize).r;
      v = (uMode == 0) ? max(v, n) : min(v, n);
    }
  }
  outColor = vec4(v, 0.0, 0.0, 1.0);
}`

/** Occlusion-edge sharpening. Input is the CLOSED nearness (dilate+erode), matching upstream:
 *  it snaps ramp pixels to the local extreme and grows the near side by `grow` px. */
export const FS_SHARPEN = `#version 300 es
precision highp float;
uniform sampler2D uSrc;      // nearness after morphological closing
uniform vec2 uSize;
uniform int uGrow;
out vec4 outColor;

const int RADIUS = 4;
const int MAX_GROW = 4;
const float THRESHOLD = 0.15;
const float NEAR_BIAS = 0.3;

float at(vec2 p) {
  return texture(uSrc, clamp(p, vec2(0.5), uSize - 0.5) / uSize).r;
}

void main() {
  vec2 p = gl_FragCoord.xy;
  float n = at(p);
  float lo = n;
  float hi = n;
  for (int k = -RADIUS; k <= RADIUS; ++k) {
    float a = at(p + vec2(float(k), 0.0));
    float b = at(p + vec2(0.0, float(k)));
    lo = min(lo, min(a, b));
    hi = max(hi, max(a, b));
  }
  if (hi - lo < THRESHOLD) {
    outColor = vec4(n, 0.0, 0.0, 1.0);
    return;
  }
  float nearFrom = lo + (hi - lo) * NEAR_BIAS;
  if (n >= nearFrom) {
    outColor = vec4(hi, 0.0, 0.0, 1.0);
    return;
  }
  int g = clamp(uGrow, 0, MAX_GROW);
  for (int dy = -MAX_GROW; dy <= MAX_GROW; ++dy) {
    if (dy < -g || dy > g) continue;
    for (int dx = -MAX_GROW; dx <= MAX_GROW; ++dx) {
      if (dx < -g || dx > g) continue;
      if (dx * dx + dy * dy > g * g) continue;
      if (at(p + vec2(float(dx), float(dy))) >= nearFrom) {
        outColor = vec4(hi, 0.0, 0.0, 1.0);
        return;
      }
    }
  }
  outColor = vec4(lo, 0.0, 0.0, 1.0);
}`

export const VERT_CARD = `#version 300 es
uniform vec2 uCardPos;    // px, from the bottom-left corner of the canvas
uniform vec2 uCardSize;   // px
uniform vec2 uViewport;   // px
out vec2 vUV;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUV = p;
  vec2 px = uCardPos + p * uCardSize;
  gl_Position = vec4(px / uViewport * 2.0 - 1.0, 0.0, 1.0);
}`

/**
 * The parallax warp: march from near to far along the shift vector and take the first
 * surface at or above the layer, i.e. near content correctly covers what is behind it.
 * Disoccluded pixels (hidden in the photo) are refilled from the background beside the edge.
 */
export const FS_WARP = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uColor;
uniform sampler2D uNear;
uniform vec2 uTexSize;
uniform vec2 uPointer;      // -1..1
uniform float uStrength;    // max shift, fraction of the card height
uniform float uFocus;       // nearness that stays put
uniform float uHasDepth;
uniform float uAlpha;
uniform float uView;        // 0 = colour, 1 = nearness debug
uniform float uEdge;        // px of soft edge falloff
uniform float uHole;        // 1 = refill disoccluded pixels, 0 = leave them
uniform float uJump;        // nearness jump that marks an occlusion edge
uniform sampler2D uShift;   // mlbw: r,g = per-layer shift (px @192), b,a = weight logits
uniform float uHasShift;    // 1 = use the learned shift map instead of ray marching
uniform float uShiftScale;  // model shift (px @192) -> our displacement
uniform float uShiftRange;  // baked shift range (px) — mirrors tools/bake_shifts.mjs
uniform float uLogitRange;  // baked logit range
out vec4 outColor;

const int MAX_STEPS = 28;
const float DISOCCLUSION_JUMP = 0.12;
const int HOLE_TAPS = 4;

float nearness(vec2 uv) {
  return texture(uNear, clamp(uv, vec2(0.0), vec2(1.0))).r;
}
vec3 colour(vec2 uv) {
  return texture(uColor, clamp(uv, vec2(0.0), vec2(1.0))).rgb;
}

// Revealed background: average a short run of background-depth samples across the
// direction of motion, so the gap reads as a soft continuation of what is behind.
vec3 holeColour(vec2 s, float bg, vec2 o) {
  vec2 dir = normalize(o * uTexSize + vec2(1e-6, 0.0));
  vec2 across = vec2(-dir.y, dir.x) / uTexSize;
  vec2 along = dir / uTexSize;
  vec3 sum = vec3(0.0);
  float weight = 0.0;
  for (int k = -HOLE_TAPS; k <= HOLE_TAPS; ++k) {
    for (int j = 0; j < 3; ++j) {
      vec2 p = s + across * float(k) * 2.0 - along * float(j) * 3.0;
      float n = nearness(p);
      if (n <= bg + 0.08) {
        float w = exp(-float(k * k) / 8.0) * exp(-float(j) / 1.5) + 1e-3;
        sum += colour(p) * w;
        weight += w;
      }
    }
  }
  return weight > 0.0 ? sum / weight : colour(s);
}

// The mlbw student predicts two *background continuation* layers (shift + blend logit each).
// It is used here ONLY where a pixel was hidden in the photo — the displacement itself stays
// depth-driven, exactly as upstream: parallax.wgsl moves pixels by (nearness - focus), and the
// row-flow / mlbw network fills what the motion revealed.
vec3 learnedFill(vec2 uv) {
  vec4 sh = texture(uShift, uv);
  float s0 = (sh.r * 2.0 - 1.0) * uShiftRange;
  float s1 = (sh.g * 2.0 - 1.0) * uShiftRange;
  float l0 = (sh.b * 2.0 - 1.0) * uLogitRange;
  float l1 = (sh.a * 2.0 - 1.0) * uLogitRange;
  float dir = uPointer.x * uShiftScale;
  vec2 uv0 = clamp(uv + vec2(s0 * dir / 192.0, 0.0), vec2(0.0), vec2(1.0));
  vec2 uv1 = clamp(uv + vec2(s1 * dir / 192.0, 0.0), vec2(0.0), vec2(1.0));
  float w0 = exp(clamp(l0 - max(l0, l1), -20.0, 0.0));
  float w1 = exp(clamp(l1 - max(l0, l1), -20.0, 0.0));
  return (colour(uv0) * w0 + colour(uv1) * w1) / max(1e-5, w0 + w1);
}

void main() {
  if (vUV.x < 0.0 || vUV.x > 1.0 || vUV.y < 0.0 || vUV.y > 1.0) discard;

  // vUV is the card quad (y up, GL style); uv is the texture space (y down, image style).
  // Textures are uploaded unflipped and sampled through this single flip, so colour and
  // nearness always agree whatever the driver does with UNPACK_FLIP_Y_WEBGL.
  vec2 uv = vec2(vUV.x, 1.0 - vUV.y);

  vec3 rgb;
  if (uView > 0.5) {
    rgb = vec3(nearness(uv));
  } else if (uHasDepth < 0.5) {
    rgb = colour(uv);
  } else {
    vec2 o = vec2(uPointer.x, -uPointer.y) * uStrength * vec2(uTexSize.y / uTexSize.x, 1.0);
    float shiftPx = length(o * uTexSize);
    if (shiftPx < 0.01) {
      rgb = colour(uv);
    } else {
      float stepsF = clamp(ceil(shiftPx), 4.0, float(MAX_STEPS));
      int steps = int(stepsF);
      vec2 prevS = uv - o * (1.0 - uFocus);
      float prevN = nearness(prevS);
      float prevDiff = prevN - 1.0;
      bool done = false;
      rgb = colour(prevS);
      if (prevDiff < 0.0) {
        for (int i = 1; i <= MAX_STEPS; ++i) {
          if (i > steps) break;
          float h = 1.0 - float(i) / stepsF;
          vec2 s = uv - o * (h - uFocus);
          float n = nearness(s);
          float diff = n - h;
          if (diff >= 0.0) {
            if (uHole > 0.5 && n - prevN > uJump) {
              // hidden behind a nearer surface in the photo: mlbw continues the background,
              // the heuristic neighbourhood average is only the fallback
              vec2 away = (prevS - s) * uTexSize;
              float len = max(length(away), 1e-4);
              vec2 holeAt = prevS + away / len * 2.0 / uTexSize;
              rgb = uHasShift > 0.5 ? learnedFill(holeAt) : holeColour(holeAt, prevN, o);
            } else {
              float t = prevDiff / (prevDiff - diff);
              rgb = colour(mix(prevS, s, t));
            }
            done = true;
            break;
          }
          prevS = s;
          prevN = n;
          prevDiff = diff;
        }
        if (!done) rgb = colour(prevS);
      }
    }
  }

  // soft edge falloff so the card reads as a plate, not a hard cut
  vec2 e = min(vUV, 1.0 - vUV) * uTexSize;
  float edge = smoothstep(0.0, max(uEdge, 0.001), min(e.x, e.y));
  outColor = vec4(rgb * edge, uAlpha);
}`
