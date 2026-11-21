// Composites the highlighter layer (premultiplied, MAX-blended) onto the canvas
// at a fixed marker opacity, underneath normal ink.

const HIGHLIGHTER_OPACITY: f32 = 0.42;

@group(0) @binding(0) var layer: texture_2d<f32>;

struct VOut {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VOut {
    var out: VOut;
    let x = f32((idx << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(idx & 2u) * 2.0 - 1.0;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    let c = textureLoad(layer, vec2<i32>(in.position.xy), 0);
    // Premultiplied output; pipeline uses PREMULTIPLIED_ALPHA_BLENDING.
    return c * HIGHLIGHTER_OPACITY;
}
