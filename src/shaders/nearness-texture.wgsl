// Copies the nearness buffer into an r16float target, once per image, for parallax.wgsl
// to sample. The compute passes keep the f32 buffer; rendering reads the texture, which
// filters in hardware (r16float is filterable everywhere, r32float only with a feature).
// A pass, not copyBufferToTexture: that needs 256-byte rows and a matching format.
struct Uniforms {
  size: vec2u,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> nearness: array<f32>;

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
  // The target is the map's own size, so each fragment is one texel.
  let c = min(vec2u(position.xy), uniforms.size - vec2u(1u));
  return vec4f(nearness[c.y * uniforms.size.x + c.x], 0.0, 0.0, 1.0);
}
