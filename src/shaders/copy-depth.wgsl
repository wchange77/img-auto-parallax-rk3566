// Copy a model output into a buffer we own, so it outlives the inference and can be reused.
// A kernel rather than copyBufferToBuffer: ONNX Runtime's buffers need not allow COPY_SRC.
struct Uniforms {
  count: u32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> copy: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < uniforms.count) {
    copy[id.x] = source[id.x];
  }
}
