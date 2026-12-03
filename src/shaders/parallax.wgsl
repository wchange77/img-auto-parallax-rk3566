// Depth parallax: the photo is displaced by its nearness map, reacting to the
// pointer or device tilt, with optional depth of field focused under the pointer.
struct Uniforms {
  resolution: vec2f,   // canvas size, device px
  depth_size: vec2f,
  colour_size: vec2f,
  pointer: vec2f,      // -1..1
  strength: f32,       // max shift, fraction of image height
  focus: f32,          // nearness that stays still (and in focus)
  has_result: f32,
  view: f32,           // 0 = colour, 1 = depth map
  blur: f32,           // depth-of-field amount, 0..1
  // object-fit: image uv = canvas uv * fit_scale + fit_offset (outside 0..1 is letterbox).
  fit_scale: vec2f,
  fit_offset: vec2f,
  // 0 = depth parallax, 1 = only what is nearer than `cutoff`, 2 = the whole image as a flat plate,
  // 3 = only what is farther than `cutoff`, the gap filled (fill-background.wgsl).
  layer: f32,
  cutoff: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
// Nearness as r16float, a copy of the compute pipeline's buffer (nearness-texture.wgsl):
// a texture so the sampler filters it in hardware and reads hit the texture cache.
@group(0) @binding(1) var nearness: texture_2d<f32>;
@group(0) @binding(2) var colour: texture_2d<f32>;
// Eased depth-of-field focus, maintained by focus.wgsl.
@group(0) @binding(3) var<storage, read> focus_state: array<f32>;
// The photo with the foreground filled in (fill-background.wgsl).
// Only read by layer 3; the other layers bind the colour texture here.
@group(0) @binding(4) var filled: texture_2d<f32>;
// Bilinear, clamp-to-edge: what the manual 4-tap filter used to do.
@group(0) @binding(5) var bilinear: sampler;

const MAX_STEPS: i32 = 64;
/** Half-width, in taps, of the background fill for revealed pixels. */
const HOLE_TAPS: i32 = 4;
/** Nearness jump between two march steps that marks an occlusion edge. */
const DISOCCLUSION_JUMP: f32 = 0.12;
/** Blur radius at blur = 1 and the farthest defocus, in image heights. */
const MAX_BLUR: f32 = 0.014;
const BLUR_TAPS: i32 = 16;
const GOLDEN_ANGLE: f32 = 2.39996323;

// `textureSampleLevel`, not `textureSample`: the march and the gathers sample in non-uniform control flow.
fn nearness_sample(uv: vec2f) -> f32 {
  return textureSampleLevel(nearness, bilinear, uv, 0.0).r;
}

/** Nearest texel, for threshold tests that do not need filtering. */
fn nearness_nearest(uv: vec2f) -> f32 {
  let size = vec2i(uniforms.depth_size);
  let c = clamp(vec2i(floor(uv * uniforms.depth_size)), vec2i(0), size - vec2i(1));
  return textureLoad(nearness, c, 0).r;
}

fn colour_sample(uv: vec2f) -> vec4f {
  return textureSampleLevel(colour, bilinear, uv, 0.0);
}

fn filled_sample(uv: vec2f) -> vec4f {
  return textureSampleLevel(filled, bilinear, uv, 0.0);
}

struct March {
  s: vec2f,
  /** Nearness at `s`, so the caller need not sample it again. */
  n: f32,
  /** 1 when the pixel was hidden in the photo (filled from the background). */
  hole: f32,
  /** Background nearness at the hole's edge. */
  background: f32,
};

fn hit(s: vec2f, n: f32) -> March {
  return March(s, n, 0.0, 0.0);
}

// A surface point s with nearness n appears at u = s + o * (n - focus).
// March layers from near to far and take the first s whose surface is at or
// above the layer, so near content correctly covers what is behind it.
fn parallax_uv(u: vec2f, o: vec2f) -> March {
  let shift_px = length(o * uniforms.depth_size);
  if (shift_px < 0.01) {
    return hit(u, nearness_sample(u));
  }
  // About one step per depth texel: the secant step on a hit smooths the surface.
  let steps = clamp(i32(ceil(shift_px)), 4, MAX_STEPS);

  var prev_s = u - o * (1.0 - uniforms.focus);
  var prev_n = nearness_sample(prev_s);
  var prev_diff = prev_n - 1.0;
  if (prev_diff >= 0.0) {
    return hit(prev_s, prev_n);
  }
  var s = prev_s;
  for (var i = 1; i <= steps; i = i + 1) {
    let h = 1.0 - f32(i) / f32(steps);
    s = u - o * (h - uniforms.focus);
    let n = nearness_sample(s);
    let diff = n - h;
    if (diff >= 0.0) {
      // Stepping from far onto a much nearer surface means this pixel was hidden
      // behind that surface in the photo: there is no real colour for it. Fill it
      // from the background beside the edge (see `hole_colour`) instead of
      // stretching the subject's edge across it. Depth edges are sharp enough
      // for this because the map is upsampled against the photo and sharpened.
      if (n - prev_n > DISOCCLUSION_JUMP) {
        // Two texels further into the background, past the edge's mixed pixels.
        let away = (prev_s - s) * uniforms.depth_size;
        let len = max(length(away), 1e-4);
        return March(prev_s + away / len * 2.0 / uniforms.depth_size, prev_n, 1.0, prev_n);
      }
      // Interpolate between the last miss and this hit for a smooth surface.
      let t = prev_diff / (prev_diff - diff);
      return hit(mix(prev_s, s, t), mix(prev_n, n, t));
    }
    prev_s = s;
    prev_n = n;
    prev_diff = diff;
  }
  return hit(s, prev_n);
}

// Revealed background: average a short run of background-depth samples across
// the direction of motion, so the gap reads as a soft continuation of what is
// behind instead of one edge pixel smeared into lines. Returns premultiplied RGBA.
fn hole_colour(m: March, o: vec2f) -> vec4f {
  let dir = normalize(o * uniforms.depth_size + vec2f(1e-6, 0.0));
  let across = vec2f(-dir.y, dir.x) / uniforms.depth_size;
  let along = dir / uniforms.depth_size;
  var sum = vec4f(0.0);
  var weight = 0.0;
  for (var k = -HOLE_TAPS; k <= HOLE_TAPS; k = k + 1) {
    for (var j = 0; j < 3; j = j + 1) {
      // Fan out across the motion, and a little deeper into the background.
      // The march advances along `o`, so the background side is `-along`.
      let p = m.s + across * f32(k) * 2.0 - along * f32(j) * 3.0;
      let n = nearness_nearest(p);
      if (n <= m.background + 0.08) {
        let w = 1.0 / (1.0 + abs(f32(k)) * 0.35);
        let c = colour_sample(p);
        sum += vec4f(c.rgb * c.a, c.a) * w;
        weight += w;
      }
    }
  }
  if (weight <= 0.0) {
    let c = colour_sample(m.s);
    return vec4f(c.rgb * c.a, c.a);
  }
  return sum / weight;
}

// Depth of field: a golden-angle disk gather whose radius grows with the
// distance from the focus depth (the depth under the pointer). Taps that are both nearer and more in focus
// than the centre are skipped, so sharp foreground does not bleed into a
// blurred background as a halo. Returns premultiplied RGBA.
fn defocused(s: vec2f, n: f32, aspect: f32) -> vec4f {
  let focus = focus_state[0];
  let defocus = smoothstep(0.04, 0.55, abs(n - focus));
  let radius = uniforms.blur * MAX_BLUR * defocus;
  let centre = colour_sample(s);
  let centre_pm = vec4f(centre.rgb * centre.a, centre.a);
  if (radius * uniforms.colour_size.y < 0.5) {
    return centre_pm;
  }
  var sum = centre_pm;
  var weight = 1.0;
  for (var i = 0; i < BLUR_TAPS; i = i + 1) {
    let k = f32(i) + 0.5;
    let r = radius * sqrt(k / f32(BLUR_TAPS));
    let a = k * GOLDEN_ANGLE;
    let tap = s + vec2f(cos(a) / aspect, sin(a)) * r;
    let tap_n = nearness_nearest(tap);
    let sharper_in_front = tap_n > n + 0.08 && abs(tap_n - focus) < abs(n - focus);
    let w = select(1.0, 0.0, sharper_in_front);
    let c = colour_sample(tap);
    sum += vec4f(c.rgb * c.a, c.a) * w;
    weight += w;
  }
  return sum / weight;
}

// Flat layers for stacking content inside a photo, like a lock-screen depth effect.
// Each moves rigidly as one plane. A cut-out (1) and the whole photo (2) share the
// foreground's average depth, so they stay in lockstep and nothing is ever revealed.
// The filled background (3) sits at the background's average depth instead: the
// cut-out slides over it, uncovering the fill where the subject was.
fn flat_layer(u: vec2f, o: vec2f, aspect: f32) -> vec4f {
  let is_background = uniforms.layer > 2.5;
  let plane = select((1.0 + uniforms.cutoff) * 0.5, uniforms.cutoff * 0.5, is_background);
  let s = u - o * (plane - uniforms.focus);
  if (any(s < vec2f(0.0)) || any(s > vec2f(1.0))) {
    return vec4f(0.0);
  }
  let n = nearness_sample(s);
  var alpha = 1.0;
  if (uniforms.layer < 1.5) {
    alpha = smoothstep(uniforms.cutoff - 0.03, uniforms.cutoff + 0.03, n);
    if (alpha <= 0.0) {
      return vec4f(0.0);
    }
  }
  if (is_background) {
    // Where the foreground was, the fill; elsewhere this is the photo itself.
    if (uniforms.view > 0.5) {
      let rgb = vec3f(0.04 + 0.92 * min(n, uniforms.cutoff));
      return vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)), 1.0);
    }
    if (uniforms.blur > 0.0 && n < uniforms.cutoff - 0.06) {
      return clamp(defocused(s, n, aspect), vec4f(0.0), vec4f(1.0));
    }
    let c = filled_sample(s);
    let a = clamp(c.a, 0.0, 1.0);
    return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)) * a, a);
  }
  if (uniforms.view > 0.5) {
    let rgb = clamp(vec3f(0.04 + 0.92 * n), vec3f(0.0), vec3f(1.0));
    return vec4f(rgb * alpha, alpha);
  }
  if (uniforms.blur > 0.0) {
    return clamp(defocused(s, n, aspect), vec4f(0.0), vec4f(1.0)) * alpha;
  }
  let c = colour_sample(s);
  let a = clamp(c.a, 0.0, 1.0) * alpha;
  // Premultiplied, so content behind shows through a cut-out's soft edge or source transparency.
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)) * a, a);
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
  if (uniforms.has_result < 0.5) {
    return vec4f(0.0);
  }
  let uv = (position.xy / max(uniforms.resolution, vec2f(1.0))) * uniforms.fit_scale + uniforms.fit_offset;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) {
    return vec4f(0.0);
  }
  let aspect = uniforms.colour_size.x / max(uniforms.colour_size.y, 1.0);
  // Offset in image heights so x and y move equally on screen.
  let o = -uniforms.pointer * uniforms.strength * vec2f(1.0 / aspect, 1.0);

  // Zoom in just enough that shifted edges never reveal outside the image,
  // scaled by the pointer so the resting frame matches the plain <img>.
  let pull = max(abs(uniforms.pointer.x), abs(uniforms.pointer.y));
  let reach = uniforms.strength * max(uniforms.focus, 1.0 - uniforms.focus) * pull;
  let zoom = 1.0 - 2.0 * max(reach / aspect, reach);
  let u = vec2f(0.5) + (uv - vec2f(0.5)) * zoom;

  if (uniforms.layer > 0.5) {
    return flat_layer(u, o, aspect);
  }

  let m = parallax_uv(u, o);
  let s = m.s;
  let n = m.n;
  if (uniforms.view > 0.5) {
    let rgb = vec3f(0.04 + 0.92 * select(n, m.background, m.hole > 0.5));
    return vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)), 1.0);
  }
  if (m.hole > 0.5) {
    return clamp(hole_colour(m, o), vec4f(0.0), vec4f(1.0));
  }
  if (uniforms.blur > 0.0) {
    return clamp(defocused(s, n, aspect), vec4f(0.0), vec4f(1.0));
  }
  let c = colour_sample(s);
  let a = clamp(c.a, 0.0, 1.0);
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)) * a, a);
}
