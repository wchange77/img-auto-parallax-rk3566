// Depth-of-field focus that follows the pointer. Averages the nearness under
// the pointer and eases the stored focus toward it, so focus pulls smoothly
// instead of snapping at object edges. One invocation per frame.
struct Uniforms {
  point: vec2f,      // pointer position over the image, 0..1
  follow: f32,       // 0 = use `focus`, 1 = use the depth under the pointer
  focus: f32,        // fallback focus (focus-depth)
  ease: f32,         // 0..1 step toward the target this frame
  depth_size: vec2f,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> nearness: array<f32>;
@group(0) @binding(2) var<storage, read_write> focus_state: array<f32>;

fn nearness_at(uv: vec2f) -> f32 {
  let size = vec2i(uniforms.depth_size);
  let c = clamp(vec2i(uv * uniforms.depth_size), vec2i(0), size - vec2i(1));
  return nearness[u32(c.y) * u32(size.x) + u32(c.x)];
}

@compute @workgroup_size(1)
fn main() {
  // Centre plus a ring of 8, about 2% of the image around the pointer.
  var sum = nearness_at(uniforms.point) * 2.0;
  var weight = 2.0;
  for (var i = 0; i < 8; i = i + 1) {
    let a = f32(i) * 0.785398;
    let tap = uniforms.point + vec2f(cos(a), sin(a)) * 0.02;
    sum += nearness_at(clamp(tap, vec2f(0.0), vec2f(1.0)));
    weight += 1.0;
  }
  let goal = mix(uniforms.focus, sum / weight, uniforms.follow);
  focus_state[0] = mix(focus_state[0], goal, clamp(uniforms.ease, 0.0, 1.0));
}
