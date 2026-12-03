// Joint bilateral upsampling (Kopf et al. 2007): resamples nearness to the colour
// image's resolution, weighting each low-res depth texel by how similar its colour
// is to this pixel's colour. Depth edges snap to the photo's own edges instead of
// the model's soft, low-res ones, which is what keeps parallax edges clean.
// Mirrored on the CPU by `jointBilateralUpsample` in depth-map.ts.
struct Uniforms {
  low_size: vec2u,
  high_size: vec2u,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> low: array<f32>;
@group(0) @binding(2) var colour: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> high: array<f32>;

const RADIUS: i32 = 2;
/** Spatial falloff, in low-res texels. */
const SIGMA_SPACE: f32 = 1.0;
/** Colour falloff, RGB distance in 0..1. */
const SIGMA_RANGE: f32 = 0.08;

fn colour_at(p: vec2i) -> vec3f {
  let c = clamp(p, vec2i(0), vec2i(uniforms.high_size) - vec2i(1));
  return textureLoad(colour, c, 0).rgb;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= uniforms.high_size.x || id.y >= uniforms.high_size.y) {
    return;
  }
  let low_size = vec2f(uniforms.low_size);
  let scale = vec2f(uniforms.high_size) / low_size;
  // This pixel's position in low-res texel space.
  let q = (vec2f(id.xy) + vec2f(0.5)) / scale - vec2f(0.5);
  let base = vec2i(floor(q));
  let centre = colour_at(vec2i(id.xy));
  var sum = 0.0;
  var weight = 0.0;
  for (var dy = -RADIUS; dy <= RADIUS + 1; dy = dy + 1) {
    for (var dx = -RADIUS; dx <= RADIUS + 1; dx = dx + 1) {
      let j = clamp(base + vec2i(dx, dy), vec2i(0), vec2i(uniforms.low_size) - vec2i(1));
      let d = vec2f(j) - q;
      let ws = exp(-dot(d, d) / (2.0 * SIGMA_SPACE * SIGMA_SPACE));
      let guide = colour_at(vec2i((vec2f(j) + vec2f(0.5)) * scale));
      let diff = guide - centre;
      let wr = exp(-dot(diff, diff) / (2.0 * SIGMA_RANGE * SIGMA_RANGE));
      let w = ws * wr + 1e-6;
      sum += low[u32(j.y) * uniforms.low_size.x + u32(j.x)] * w;
      weight += w;
    }
  }
  high[id.y * uniforms.high_size.x + id.x] = sum / weight;
}
