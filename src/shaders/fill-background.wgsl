// Background fill for `layer="background"`: the photo with everything nearer than
// `cutoff` removed, the gap filled from the background around it (push-pull).
//
// One kernel, four modes, over a mip pyramid of packed RGBA8 texels in one buffer
// (alpha = how much real background a texel holds):
// - 0 seed: level 0 from the photo; texels near the foreground get weight 0
// - 1 push: level k → k+1, a weighted 2×2 average
// - 2 pull: level k+1 → k, holes take the coarser level's colour
// - pull runs from the top down, so level 0 ends up opaque everywhere
// Level 0 is also written to `filled`, the texture parallax.wgsl samples.
struct Uniforms {
  /** Size of the level written. */
  size: vec2u,
  /** Size of the level read (children for push, parent for pull). */
  other_size: vec2u,
  /** Texel offset of the level written. */
  offset: u32,
  /** Texel offset of the level read. */
  other_offset: u32,
  mode: u32,
  /** Radius, in texels, the foreground is grown by before filling (seed only). */
  grow: i32,
  cutoff: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> nearness: array<f32>;
@group(0) @binding(2) var colour: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> pyramid: array<u32>;
@group(0) @binding(4) var filled: texture_storage_2d<rgba8unorm, write>;

fn unpack(p: u32) -> vec4f {
  return vec4f(
    f32(p & 0xffu),
    f32((p >> 8u) & 0xffu),
    f32((p >> 16u) & 0xffu),
    f32((p >> 24u) & 0xffu),
  ) / 255.0;
}

fn pack(c: vec4f) -> u32 {
  let q = vec4u(round(clamp(c, vec4f(0.0), vec4f(1.0)) * 255.0));
  return q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
}

fn read_other(texel: vec2i) -> vec4f {
  let c = clamp(texel, vec2i(0), vec2i(uniforms.other_size) - vec2i(1));
  return unpack(pyramid[uniforms.other_offset + u32(c.y) * uniforms.other_size.x + u32(c.x)]);
}

fn seed(id: vec2i) -> vec4f {
  let size = vec2i(uniforms.size);
  let limit = size - vec2i(1);
  // Grow the foreground a little: its edge pixels mix in its colour.
  let r = uniforms.grow;
  var near = 0.0;
  for (var dy = -r; dy <= r; dy = dy + 1) {
    for (var dx = -r; dx <= r; dx = dx + 1) {
      if (dx * dx + dy * dy > r * r) {
        continue;
      }
      let p = clamp(id + vec2i(dx, dy), vec2i(0), limit);
      near = max(near, nearness[u32(p.y) * u32(size.x) + u32(p.x)]);
    }
  }
  let weight = 1.0 - smoothstep(uniforms.cutoff - 0.06, uniforms.cutoff - 0.02, near);
  let rgb = textureLoad(colour, id, 0).rgb;
  return vec4f(rgb, weight);
}

fn push(id: vec2i) -> vec4f {
  var sum = vec3f(0.0);
  var weight = 0.0;
  for (var dy = 0; dy < 2; dy = dy + 1) {
    for (var dx = 0; dx < 2; dx = dx + 1) {
      let c = read_other(id * 2 + vec2i(dx, dy));
      sum += c.rgb * c.a;
      weight += c.a;
    }
  }
  if (weight <= 0.0) {
    return vec4f(0.0);
  }
  // Any real background below makes the coarse texel count: holes fill from the nearest one.
  return vec4f(sum / weight, min(1.0, weight));
}

fn pull(id: vec2i) -> vec4f {
  let index = uniforms.offset + u32(id.y) * uniforms.size.x + u32(id.x);
  let fine = unpack(pyramid[index]);
  if (fine.a >= 1.0) {
    return fine;
  }
  // Bilinear from the coarser level, which is already filled.
  let p = (vec2f(id) + 0.5) * vec2f(uniforms.other_size) / vec2f(uniforms.size) - 0.5;
  let base = floor(p);
  let f = p - base;
  let i = vec2i(base);
  let top = mix(read_other(i).rgb, read_other(i + vec2i(1, 0)).rgb, f.x);
  let bottom = mix(read_other(i + vec2i(0, 1)).rgb, read_other(i + vec2i(1, 1)).rgb, f.x);
  let coarse = mix(top, bottom, f.y);
  return vec4f(mix(coarse, fine.rgb, fine.a), 1.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= uniforms.size.x || gid.y >= uniforms.size.y) {
    return;
  }
  let id = vec2i(gid.xy);
  var out: vec4f;
  switch uniforms.mode {
    case 0u: { out = seed(id); }
    case 1u: { out = push(id); }
    default: { out = pull(id); }
  }
  pyramid[uniforms.offset + gid.y * uniforms.size.x + gid.x] = pack(out);
  // Seed, then pull, write level 0 (push never does): the last write is the filled photo.
  if (uniforms.offset == 0u) {
    textureStore(filled, id, vec4f(out.rgb, 1.0));
  }
}
