// Etch pasted images: mipmapped textured quads in 64-bit world space (rebased via render_origin).
// Drawn above the dot grid and below highlighter + ink so you can highlight and annotate over screenshots.

struct ImageUniforms {
    center_rel: vec2<f32>,
    viewport: vec2<f32>,
    zoom: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

struct VertexIn {
    @location(0) world_rel: vec2<f32>,
    @location(1) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: ImageUniforms;
@group(1) @binding(0) var img_tex: texture_2d<f32>;
@group(1) @binding(1) var img_sampler: sampler;

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    let px = (in.world_rel - u.center_rel) * u.zoom + u.viewport * 0.5;
    let ndc = vec2<f32>(px.x / u.viewport.x * 2.0 - 1.0, 1.0 - px.y / u.viewport.y * 2.0);
    out.position = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return textureSample(img_tex, img_sampler, in.uv);
}
