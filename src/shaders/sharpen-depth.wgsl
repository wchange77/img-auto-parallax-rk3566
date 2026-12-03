// Turns soft depth edges into steps, at full resolution. After joint bilateral
// upsampling the edges follow the photo, but still ramp over a few pixels;
// parallax would stretch those ramp pixels across revealed background. Where a
// small window spans a large depth range (an occlusion edge), each pixel snaps to
// one of the local extremes. Gentle slopes, like a receding floor, stay.
// The snap leans to the near side: an edge pixel mixes both colours, and moving it
// with the subject is invisible, while leaving it behind draws a ghost outline.
// On top of that, the near side grows by `grow` px into the far side, so the
// subject carries a thin rim of its surroundings instead of leaving its own rim behind.
struct Uniforms {
  size: vec2u,
  /** Pixels the near side grows at an occlusion edge, at most RADIUS. */
  grow: i32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> nearness: array<f32>;
@group(0) @binding(2) var<storage, read_write> sharpened: array<f32>;

const RADIUS: i32 = 4;
/** Local nearness range above which a window counts as an occlusion edge. */
const THRESHOLD: f32 = 0.15;
/** Fraction of the local range above the far extreme that already counts as near. */
const NEAR_BIAS: f32 = 0.3;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= uniforms.size.x || id.y >= uniforms.size.y) {
    return;
  }
  let limit = vec2i(uniforms.size) - vec2i(1);
  let index = id.y * uniforms.size.x + id.x;
  let n = nearness[index];
  var lo = n;
  var hi = n;
  // A plus-shaped window: cheap, and enough to find the two sides of an edge.
  for (var k = -RADIUS; k <= RADIUS; k = k + 1) {
    let h = clamp(vec2i(i32(id.x) + k, i32(id.y)), vec2i(0), limit);
    let v = clamp(vec2i(i32(id.x), i32(id.y) + k), vec2i(0), limit);
    let a = nearness[u32(h.y) * uniforms.size.x + u32(h.x)];
    let b = nearness[u32(v.y) * uniforms.size.x + u32(v.x)];
    lo = min(lo, min(a, b));
    hi = max(hi, max(a, b));
  }
  if (hi - lo < THRESHOLD) {
    sharpened[index] = n;
    return;
  }
  let near_from = lo + (hi - lo) * NEAR_BIAS;
  if (n >= near_from) {
    sharpened[index] = hi;
    return;
  }
  // A far pixel within `grow` px of the near side joins it.
  let g = uniforms.grow;
  for (var dy = -g; dy <= g; dy = dy + 1) {
    for (var dx = -g; dx <= g; dx = dx + 1) {
      if (dx * dx + dy * dy > g * g) {
        continue;
      }
      let p = clamp(vec2i(id.xy) + vec2i(dx, dy), vec2i(0), limit);
      if (nearness[u32(p.y) * uniforms.size.x + u32(p.x)] >= near_from) {
        sharpened[index] = hi;
        return;
      }
    }
  }
  sharpened[index] = lo;
}
