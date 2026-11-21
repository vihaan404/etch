// Etch monoline ink: every stroke segment is drawn as an analytic SDF capsule.
// Round caps & joins come for free and edges stay razor-sharp at every zoom level
// (no tessellation, no re-meshing when zooming).
//
// Points live in a storage buffer as f32 offsets from a CPU-side f64 "render origin"
// that is re-based when the camera travels far, so precision never degrades.

struct StrokeUniforms {
    // Camera center relative to the render origin (world units).
    center_rel: vec2<f32>,
    // Viewport size in physical pixels.
    viewport: vec2<f32>,
    // Physical pixels per world unit.
    zoom: f32,
    // Minimum on-screen radius; thinner strokes fade instead of aliasing/vanishing.
    min_radius_px: f32,
    _pad: vec2<f32>,
};

struct InkPoint {
    pos: vec2<f32>,
    // Radius in world units. Negative => this point ends its stroke (no segment to next).
    // Zero => deleted point (collapsed, draws nothing).
    radius: f32,
    // Packed RGBA8 (R in low byte).
    color: u32,
};

@group(0) @binding(0) var<uniform> u: StrokeUniforms;
@group(1) @binding(0) var<storage, read> pts: array<InkPoint>;

struct VOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) a: vec2<f32>,
    @location(1) @interpolate(flat) b: vec2<f32>,
    @location(2) @interpolate(flat) r0_px: f32,
    @location(3) @interpolate(flat) r1_px: f32,
    @location(4) @interpolate(flat) fade0: f32,
    @location(5) @interpolate(flat) fade1: f32,
    @location(6) @interpolate(flat) color: vec4<f32>,
    @location(7) @interpolate(flat) has_prev: f32,
};

fn world_to_px(p: vec2<f32>) -> vec2<f32> {
    return (p - u.center_rel) * u.zoom + u.viewport * 0.5;
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    var out: VOut;
    let p0 = pts[ii];
    let p1 = pts[ii + 1u];

    if (p0.radius <= 0.0) {
        // End-of-stroke or deleted point: emit a degenerate (clipped) vertex.
        out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let a = world_to_px(p0.pos);
    let b = world_to_px(p1.pos);
    let true_r0 = p0.radius * u.zoom;
    let p1_abs = abs(p1.radius);
    let true_r1 = select(true_r0, p1_abs * u.zoom, p1_abs > 1e-6);
    let r0 = max(true_r0, u.min_radius_px);
    let r1 = max(true_r1, u.min_radius_px);
    let ext = max(r0, r1) + 1.5;

    let min_p = min(a, b) - vec2<f32>(ext);
    let max_p = max(a, b) + vec2<f32>(ext);
    if (max_p.x < 0.0 || max_p.y < 0.0 || min_p.x > u.viewport.x || min_p.y > u.viewport.y) {
        out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let d = b - a;
    let len = length(d);
    var dir = vec2<f32>(1.0, 0.0);
    if (len > 1e-4) {
        dir = d / len;
    }
    let nrm = vec2<f32>(-dir.y, dir.x);

    // Two triangles covering the tapered capsule's bounding rectangle (+AA margin).
    var corner = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let c = corner[vi];
    let along = mix(-ext, len + ext, c.x);
    let px = a + dir * along + nrm * (c.y * ext);

    let ndc = vec2<f32>(px.x / u.viewport.x * 2.0 - 1.0, 1.0 - px.y / u.viewport.y * 2.0);
    out.position = vec4<f32>(ndc, 0.0, 1.0);
    out.a = a;
    out.b = b;
    out.r0_px = r0;
    out.r1_px = r1;
    out.fade0 = clamp(true_r0 / u.min_radius_px, 0.08, 1.0);
    out.fade1 = clamp(true_r1 / u.min_radius_px, 0.08, 1.0);
    out.color = unpack4x8unorm(p0.color);
    var has_prev = 0.0;
    if (ii > 0u && pts[ii - 1u].radius > 0.0) {
        has_prev = 1.0;
    }
    out.has_prev = has_prev;
    return out;
}

fn coverage(in: VOut) -> f32 {
    let p = in.position.xy;
    let ab = in.b - in.a;
    let len2 = dot(ab, ab);
    var t = 0.0;
    if (len2 > 1e-8) {
        t = clamp(dot(p - in.a, ab) / len2, 0.0, 1.0);
    }
    let dist = length(p - (in.a + ab * t));
    let r_t = mix(in.r0_px, in.r1_px, t);
    let fade_t = mix(in.fade0, in.fade1, t);
    var cov = clamp(r_t - dist + 0.5, 0.0, 1.0);

    // When zoomed out to sub-pixel strokes (fade < 1.0), subtract the start-cap disk
    // already painted by the previous segment so dense curved letters don't stack alpha
    // 15x into bright blobs. At 100% zoom (fade == 1.0), this blend factor is 0 (zero seam).
    if (in.has_prev > 0.5 && fade_t < 0.99) {
        let subpixel_strength = 1.0 - smoothstep(0.65, 0.99, fade_t);
        let prev_cap = clamp(in.r0_px - length(p - in.a) + 0.5, 0.0, 1.0);
        cov = max(cov - prev_cap * subpixel_strength, 0.0);
    }

    return cov * fade_t;
}

// Normal ink: straight alpha, standard "over" blending onto the canvas.
@fragment
fn fs_pen(in: VOut) -> @location(0) vec4<f32> {
    let cov = coverage(in);
    if (cov <= 0.0) {
        discard;
    }
    return vec4<f32>(in.color.rgb, in.color.a * cov);
}

// Highlighter: written into an offscreen layer with MAX blending, so overlapping
// segments / strokes never double-darken. The layer is composited behind normal ink.
@fragment
fn fs_highlight(in: VOut) -> @location(0) vec4<f32> {
    let cov = coverage(in);
    if (cov <= 0.0) {
        discard;
    }
    let a = cov * in.color.a;
    return vec4<f32>(in.color.rgb * a, a);
}
