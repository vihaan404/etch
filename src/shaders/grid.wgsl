// Full-screen GPU dot-grid + origin crosshair shader for Etch's infinite canvas.
// All modular grid offsets are computed in f64 on the CPU and passed as small f32
// screen-space offsets so the grid stays razor-sharp even millions of units away.

struct GridUniforms {
    // Minor grid spacing in physical pixels, major grid spacing (4x minor),
    // smooth fade factor for minor dots in [0, 1], and grid_enabled (0.0 or 1.0).
    minor_step_px: f32,
    major_step_px: f32,
    minor_fade: f32,
    grid_enabled: f32,

    // Screen-space offset of world coordinate 0 modulo step (in [0, step_px)).
    minor_offset_px: vec2<f32>,
    major_offset_px: vec2<f32>,

    // Screen-space position of world origin (0, 0), dot radius in physical px,
    // and origin_visible flag (1.0 when near viewport, 0.0 when far offscreen).
    origin_screen_px: vec2<f32>,
    dot_radius_px: f32,
    origin_visible: f32,
};

@group(0) @binding(0)
var<uniform> u: GridUniforms;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
};

// Oversized fullscreen triangle (3 vertices, zero vertex buffers).
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOut {
    var out: VertexOut;
    let x = f32((idx << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(idx & 2u) * 2.0 - 1.0;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

fn nearest_dot_distance(frag_px: vec2<f32>, offset_px: vec2<f32>, step_px: f32) -> f32 {
    // Compute distance from current pixel to nearest lattice point.
    let p = frag_px + offset_px;
    let cell = p - floor(p / step_px + 0.5) * step_px;
    return length(cell);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Pitch-black #000000 base canvas.
    var color = vec3<f32>(0.0, 0.0, 0.0);
    let frag_px = in.position.xy;

    if u.grid_enabled > 0.5 {
        let aa = 0.85;
        let r_minor = u.dot_radius_px;
        let r_major = u.dot_radius_px * 1.4;

        let d_minor = nearest_dot_distance(frag_px, u.minor_offset_px, u.minor_step_px);
        let minor_mask = 1.0 - smoothstep(r_minor - aa, r_minor + aa, d_minor);

        let d_major = nearest_dot_distance(frag_px, u.major_offset_px, u.major_step_px);
        let major_mask = 1.0 - smoothstep(r_major - aa, r_major + aa, d_major);

        // Crisp, clearly visible dark-mode dot grid (Justin Sung style).
        let minor_alpha = minor_mask * 0.28 * u.minor_fade;
        let major_alpha = major_mask * 0.48;

        let dot_brightness = max(minor_alpha, major_alpha);
        // Slightly cool neutral tint so dots feel crisp on AMOLED/IPS displays.
        color = max(color, vec3<f32>(0.82, 0.88, 1.0) * dot_brightness);
    }

    // Subtle spatial anchor crosshair at world origin (0, 0).
    if u.origin_visible > 0.5 {
        let d = abs(frag_px - u.origin_screen_px);
        let arm_len = 10.0 * max(1.0, u.dot_radius_px);
        let half_thick = 0.75 * max(1.0, u.dot_radius_px * 0.8);

        let h_bar = (1.0 - smoothstep(half_thick - 0.5, half_thick + 0.5, d.y))
                  * (1.0 - smoothstep(arm_len - 1.0, arm_len + 1.0, d.x));
        let v_bar = (1.0 - smoothstep(half_thick - 0.5, half_thick + 0.5, d.x))
                  * (1.0 - smoothstep(arm_len - 1.0, arm_len + 1.0, d.y));
        let cross = max(h_bar, v_bar);

        // Soft cyan-tinted origin mark.
        let origin_col = vec3<f32>(0.22, 0.74, 0.97) * (0.45 * cross);
        color = max(color, origin_col);
    }

    return vec4<f32>(color, 1.0);
}
