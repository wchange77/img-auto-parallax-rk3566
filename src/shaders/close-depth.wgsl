// One half of a morphological closing of nearness (dilate, then erode): run
// once with mode 0 (max) and again with mode 1 (min) on the result. Closing
// fills thin far-depth slivers that cut into a near surface, like the feathered
// top edge of a roof against the sky, without growing the surface itself.
// Left alone, those slivers keep the near surface's colour but the far depth,
// so they stay behind as a ghost outline when the surface moves.
struct Uniforms {
  size: vec2u,
  radius: i32,
  /** 0 = max (dilate the near side), 1 = min (erode it back). */
  mode: u32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> closed: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= uniforms.size.x || id.y >= uniforms.size.y) {
    return;
  }
  let limit = vec2i(uniforms.size) - vec2i(1);
  let r = uniforms.radius;
  let index = id.y * uniforms.size.x + id.x;
  var value = source[index];
  for (var dy = -r; dy <= r; dy = dy + 1) {
    for (var dx = -r; dx <= r; dx = dx + 1) {
      // A disc, so diagonal edges are treated like straight ones.
      if (dx * dx + dy * dy > r * r) {
        continue;
      }
      let p = clamp(vec2i(id.xy) + vec2i(dx, dy), vec2i(0), limit);
      let n = source[u32(p.y) * uniforms.size.x + u32(p.x)];
      value = select(max(value, n), min(value, n), uniforms.mode == 1u);
    }
  }
  closed[index] = value;
}
