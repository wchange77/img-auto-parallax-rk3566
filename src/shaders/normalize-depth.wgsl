// Converts the model's raw output into 0..1 nearness in a buffer we own, so the
// parallax view can keep redrawing after ONNX Runtime releases its tensor.
struct Uniforms {
  count: u32,
  mode: f32,
  near_meters: f32,
  far_meters: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> depth: array<f32>;
@group(0) @binding(2) var<storage, read> range: array<u32>;
@group(0) @binding(3) var<storage, read_write> nearness: array<f32>;

const PRESENTATION_AUTO_RANGE: f32 = 1.0;

fn value_of(key: u32) -> f32 {
  let bits = select(~key, key & 0x7fffffffu, (key & 0x80000000u) != 0u);
  return bitcast<f32>(bits);
}

fn nearness_of(value: f32) -> f32 {
  if (uniforms.mode == PRESENTATION_AUTO_RANGE) {
    // Relative models output inverse depth: larger means nearer.
    let lo = value_of(range[0]);
    let hi = value_of(range[1]);
    let span = hi - lo;
    if (span <= 0.0) {
      return 0.0;
    }
    return clamp((value - lo) / span, 0.0, 1.0);
  }

  let near = max(uniforms.near_meters, 1e-3);
  let far = max(uniforms.far_meters, near * 1.001);
  let d = clamp(value, near, far);
  return clamp(1.0 - log(d / near) / log(far / near), 0.0, 1.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= uniforms.count) {
    return;
  }
  let value = depth[id.x];
  nearness[id.x] = select(0.0, nearness_of(value), value == value);
}
