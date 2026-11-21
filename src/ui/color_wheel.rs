//! Perceptual OKLCH-based Copic-inspired Color Picker.
//!
//! Renders concentric annular rings of perceptually uniform hues tuned for high contrast
//! on Etch's pitch-black `#000000` canvas, plus a quick neutral bar and Copic-style code readout.

use egui::{Color32, CornerRadius, FontId, Pos2, Sense, Shape, Stroke, Vec2};

use super::UiAction;

pub const SECTORS: usize = 18;
pub const RINGS: usize = 4;
pub const INNER_R: f32 = 24.0;
pub const OUTER_R: f32 = 96.0;
pub const PICKER_WIDTH: f32 = 224.0;

const HUE_OFFSET_DEG: f32 = 25.0;

/// `(lightness, chroma)` per ring from inner (deep) to outer (luminous pastel).
const RING_PARAMS: [(f32, f32); RINGS] = [
    (0.56, 0.16),
    (0.72, 0.19),
    (0.82, 0.16),
    (0.90, 0.09),
];

/// Quick neutral swatches below the Copic wheel.
const NEUTRALS: [([u8; 3], &str); 6] = [
    ([248, 250, 252], "N0"),
    ([254, 243, 199], "W0"),
    ([226, 232, 240], "C1"),
    ([203, 213, 225], "C3"),
    ([148, 163, 184], "C5"),
    ([100, 116, 139], "C7"),
];

/// Converts OKLCH `(L in 0..1, C >= 0, h_deg in 0..360)` to gamma-encoded sRGB `[u8; 3]`.
pub fn oklch_to_srgb(l: f32, c: f32, h_deg: f32) -> [u8; 3] {
    let h = h_deg.to_radians();
    let a = c * h.cos();
    let b = c * h.sin();

    let l_ = l + 0.396_337_78 * a + 0.215_803_76 * b;
    let m_ = l - 0.105_561_346 * a - 0.063_854_17 * b;
    let s_ = l - 0.089_484_18 * a - 1.291_485_5 * b;

    let l3 = l_ * l_ * l_;
    let m3 = m_ * m_ * m_;
    let s3 = s_ * s_ * s_;

    let r_lin = 4.076_741_7 * l3 - 3.307_711_6 * m3 + 0.230_969_93 * s3;
    let g_lin = -1.268_438 * l3 + 2.609_757_4 * m3 - 0.341_319_4 * s3;
    let b_lin = -0.004_196_086_3 * l3 - 0.703_418_6 * m3 + 1.707_614_7 * s3;

    [
        linear_to_srgb_u8(r_lin),
        linear_to_srgb_u8(g_lin),
        linear_to_srgb_u8(b_lin),
    ]
}

/// Converts gamma-encoded sRGB `[u8; 3]` to `(L in 0..1, C >= 0, h_deg in 0..360)`.
pub fn srgb_to_oklch(rgb: [u8; 3]) -> (f32, f32, f32) {
    let r = srgb_u8_to_linear(rgb[0]);
    let g = srgb_u8_to_linear(rgb[1]);
    let b = srgb_u8_to_linear(rgb[2]);

    let l = 0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b;
    let m = 0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b;
    let s = 0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    let ok_l = 0.210_454_26 * l_ + 0.793_617_8 * m_ - 0.004_072_047 * s_;
    let ok_a = 1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_;
    let ok_b = 0.025_904_037 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_;

    let c = (ok_a * ok_a + ok_b * ok_b).sqrt();
    let mut h = ok_b.atan2(ok_a).to_degrees();
    if h < 0.0 {
        h += 360.0;
    }
    (ok_l.clamp(0.0, 1.0), c, h)
}

/// Maps an sRGB color to a Copic-inspired perceptual code (e.g. `N0`, `B24`, `Y15`, `RV17`).
pub fn copic_label(rgb: [u8; 3]) -> String {
    let (l, c, h) = srgb_to_oklch(rgb);
    if c < 0.025 {
        let idx = ((1.0 - l) * 9.0).round().clamp(0.0, 9.0) as u8;
        return format!("N{idx}");
    }
    let family = match h {
        h if !(20.0..348.0).contains(&h) => "RV",
        h if h < 44.0 => "R",
        h if h < 74.0 => "YR",
        h if h < 108.0 => "Y",
        h if h < 138.0 => "YG",
        h if h < 168.0 => "G",
        h if h < 204.0 => "BG",
        h if h < 252.0 => "B",
        h if h < 292.0 => "BV",
        _ => "V",
    };
    let sat_digit = ((1.0 - (c / 0.24).clamp(0.0, 1.0)) * 4.0).round() as u8;
    let val_digit = ((1.0 - l.clamp(0.2, 0.98)) * 9.0).round().clamp(0.0, 9.0) as u8;
    format!("{family}{sat_digit}{val_digit}")
}

#[inline]
fn sector_color(ring: usize, sector: usize) -> [u8; 3] {
    let (l, c) = RING_PARAMS[ring];
    let h = HUE_OFFSET_DEG + (sector as f32 + 0.5) * (360.0 / SECTORS as f32);
    oklch_to_srgb(l, c, h)
}

/// Hit-tests the annular Copic wheel centered at `center`.
pub fn hit_test_wheel(center: Pos2, pos: Pos2) -> Option<[u8; 3]> {
    let d = pos - center;
    let r = d.length();
    if r < INNER_R || r > OUTER_R {
        return None;
    }
    let ring_w = (OUTER_R - INNER_R) / RINGS as f32;
    let ring = (((r - INNER_R) / ring_w).floor() as usize).min(RINGS - 1);

    let mut angle = d.y.atan2(d.x).to_degrees();
    if angle < 0.0 {
        angle += 360.0;
    }
    let sector = (((angle / 360.0) * SECTORS as f32).floor() as usize) % SECTORS;
    Some(sector_color(ring, sector))
}

pub fn show_color_picker(
    ctx: &egui::Context,
    anchor_pos: Pos2,
    active_color: [u8; 4],
) -> Option<UiAction> {
    let mut action: Option<UiAction> = None;
    let active_rgb = [active_color[0], active_color[1], active_color[2]];
    let (mut cur_l, mut cur_c, cur_h) = srgb_to_oklch(active_rgb);
    let copic = copic_label(active_rgb);
    let hex = format!("#{:02X}{:02X}{:02X}", active_rgb[0], active_rgb[1], active_rgb[2]);

    egui::Area::new(egui::Id::unique("etch_copic_color_picker"))
        .order(egui::Order::Foreground)
        .fixed_pos(anchor_pos)
        .fade_in(false)
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(22, 23, 27, 250))
                .stroke(Stroke::NONE)
                .corner_radius(CornerRadius::same(10))
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(PICKER_WIDTH - 20.0);
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);

                    // Header: active dot + Copic code + hex + close button
                    ui.horizontal(|ui| {
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(16.0), egui::Sense::hover());
                        ui.painter().circle_filled(
                            dot_rect.center(),
                            7.0,
                            Color32::from_rgb(active_rgb[0], active_rgb[1], active_rgb[2]),
                        );
                        ui.painter().circle_stroke(
                            dot_rect.center(),
                            7.5,
                            Stroke::new(1.0, Color32::from_rgb(220, 226, 236)),
                        );
                        ui.label(
                            egui::RichText::new(copic)
                                .font(FontId::monospace(12.0))
                                .strong()
                                .color(Color32::from_rgb(236, 240, 248)),
                        );
                        ui.label(
                            egui::RichText::new(hex)
                                .font(FontId::monospace(11.0))
                                .color(Color32::from_rgb(138, 150, 168)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let close = ui.add(
                                egui::Button::new(
                                    egui::RichText::new("×")
                                        .font(FontId::proportional(14.0))
                                        .color(Color32::from_rgb(180, 188, 202)),
                                )
                                .fill(Color32::from_rgb(28, 28, 38))
                                .stroke(Stroke::new(1.0, Color32::from_rgb(46, 46, 60)))
                                .corner_radius(CornerRadius::same(5))
                                .min_size(Vec2::splat(20.0)),
                            );
                            if close.clicked() {
                                action = Some(UiAction::CloseColorPicker);
                                close.surrender_focus();
                            }
                            let reset = ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new("Reset")
                                            .font(FontId::proportional(10.5))
                                            .color(Color32::from_rgb(170, 178, 192)),
                                    )
                                    .fill(Color32::from_rgb(32, 34, 40))
                                    .stroke(Stroke::NONE)
                                    .corner_radius(CornerRadius::same(5))
                                    .min_size(Vec2::new(38.0, 20.0)),
                                )
                                .on_hover_text("Reset this color slot to default");
                            if reset.clicked() {
                                action = Some(UiAction::ResetPaletteSlot);
                                reset.surrender_focus();
                            }
                        });
                    });

                    // Annular OKLCH Copic Wheel
                    let wheel_size = OUTER_R * 2.0 + 6.0;
                    let (wheel_rect, wheel_resp) =
                        ui.allocate_exact_size(Vec2::splat(wheel_size), Sense::click_and_drag());
                    let center = wheel_rect.center();
                    let painter = ui.painter();
                    let hover_pos = wheel_resp.hover_pos();

                    let ring_w = (OUTER_R - INNER_R) / RINGS as f32;
                    let sector_rad = std::f32::consts::TAU / SECTORS as f32;
                    let mut best_match: Option<(usize, usize, f32)> = None;

                    for ring in 0..RINGS {
                        let r0 = INNER_R + ring as f32 * ring_w + 0.6;
                        let r1 = INNER_R + (ring + 1) as f32 * ring_w - 0.6;
                        for sector in 0..SECTORS {
                            let rgb = sector_color(ring, sector);
                            let dist = color_dist_sq(rgb, active_rgb);
                            if best_match.is_none_or(|(_, _, d)| dist < d) {
                                best_match = Some((ring, sector, dist));
                            }

                            let a0 = sector as f32 * sector_rad + 0.014;
                            let a1 = (sector + 1) as f32 * sector_rad - 0.014;
                            let col = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);

                            // Subdivide arc into 2 quads so the ring looks smooth.
                            for sub in 0..2 {
                                let sa0 = a0 + (a1 - a0) * (sub as f32 * 0.5);
                                let sa1 = a0 + (a1 - a0) * ((sub + 1) as f32 * 0.5);
                                let pts = vec![
                                    Pos2::new(center.x + sa0.cos() * r0, center.y + sa0.sin() * r0),
                                    Pos2::new(center.x + sa0.cos() * r1, center.y + sa0.sin() * r1),
                                    Pos2::new(center.x + sa1.cos() * r1, center.y + sa1.sin() * r1),
                                    Pos2::new(center.x + sa1.cos() * r0, center.y + sa1.sin() * r0),
                                ];
                                painter.add(Shape::convex_polygon(pts, col, Stroke::NONE));
                            }

                            // Highlight hovered cell
                            if let Some(hp) = hover_pos
                                && hit_test_wheel(center, hp) == Some(rgb)
                            {
                                let mid_a = (a0 + a1) * 0.5;
                                let mid_r = (r0 + r1) * 0.5;
                                painter.circle_stroke(
                                    Pos2::new(
                                        center.x + mid_a.cos() * mid_r,
                                        center.y + mid_a.sin() * mid_r,
                                    ),
                                    6.5,
                                    Stroke::new(1.5, Color32::WHITE),
                                );
                            }
                        }
                    }

                    // Outline nearest Copic swatch if chromatic
                    if cur_c >= 0.03
                        && let Some((ring, sector, _)) = best_match
                    {
                        let r_mid = INNER_R + (ring as f32 + 0.5) * ring_w;
                        let a_mid = (sector as f32 + 0.5) * sector_rad;
                        painter.circle_stroke(
                            Pos2::new(
                                center.x + a_mid.cos() * r_mid,
                                center.y + a_mid.sin() * r_mid,
                            ),
                            6.5,
                            Stroke::new(2.0, Color32::from_rgb(14, 14, 20)),
                        );
                        painter.circle_stroke(
                            Pos2::new(
                                center.x + a_mid.cos() * r_mid,
                                center.y + a_mid.sin() * r_mid,
                            ),
                            7.5,
                            Stroke::new(1.5, Color32::WHITE),
                        );
                    }

                    // Center preview dot inside the wheel
                    painter.circle_filled(
                        center,
                        INNER_R - 4.0,
                        Color32::from_rgb(active_rgb[0], active_rgb[1], active_rgb[2]),
                    );
                    painter.circle_stroke(
                        center,
                        INNER_R - 4.0,
                        Stroke::new(1.2, Color32::from_rgb(48, 48, 62)),
                    );

                    if (wheel_resp.clicked() || wheel_resp.dragged())
                        && let Some(pos) = wheel_resp.interact_pointer_pos()
                        && let Some(rgb) = hit_test_wheel(center, pos)
                    {
                        action = Some(UiAction::SetColorRgb(rgb));
                    }
                    if wheel_resp.clicked() {
                        wheel_resp.surrender_focus();
                    }

                    // Quick Neutral Bar
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);
                        for &(rgb, label) in &NEUTRALS {
                            let (rect, resp) =
                                ui.allocate_exact_size(Vec2::new(30.0, 18.0), Sense::click());
                            let selected = rgb == active_rgb;
                            ui.painter().rect_filled(
                                rect,
                                4.0,
                                Color32::from_rgb(rgb[0], rgb[1], rgb[2]),
                            );
                            if selected {
                                ui.painter().rect_stroke(
                                    rect.expand(1.0),
                                    4.0,
                                    Stroke::new(1.8, Color32::from_rgb(56, 189, 248)),
                                    egui::StrokeKind::Outside,
                                );
                            }
                            let resp = resp.on_hover_text(label);
                            if resp.clicked() {
                                action = Some(UiAction::SetColorRgb(rgb));
                                resp.surrender_focus();
                            }
                        }
                    });

                    // Compact fine-tune sliders (Lightness & Chroma)
                    let mut changed = false;
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Light")
                                .font(FontId::proportional(11.0))
                                .color(Color32::from_rgb(138, 150, 168)),
                        );
                        let r = ui.add(
                            egui::Slider::new(&mut cur_l, 0.30..=0.98)
                                .show_value(false)
                                .trailing_fill(true),
                        );
                        changed |= r.changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Chroma")
                                .font(FontId::proportional(11.0))
                                .color(Color32::from_rgb(138, 150, 168)),
                        );
                        let r = ui.add(
                            egui::Slider::new(&mut cur_c, 0.0..=0.25)
                                .show_value(false)
                                .trailing_fill(true),
                        );
                        changed |= r.changed();
                    });
                    if changed {
                        action = Some(UiAction::SetColorRgb(oklch_to_srgb(cur_l, cur_c, cur_h)));
                    }
                });
        });

    action
}

fn color_dist_sq(a: [u8; 3], b: [u8; 3]) -> f32 {
    let dr = a[0] as f32 - b[0] as f32;
    let dg = a[1] as f32 - b[1] as f32;
    let db = a[2] as f32 - b[2] as f32;
    dr * dr + dg * dg + db * db
}

fn linear_to_srgb_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let srgb = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0).round().clamp(0.0, 255.0) as u8
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oklch_srgb_roundtrip_primaries_and_neutrals() {
        for rgb in [
            [248, 250, 252],
            [56, 189, 248],
            [250, 204, 21],
            [251, 113, 133],
            [74, 222, 128],
        ] {
            let (l, c, h) = srgb_to_oklch(rgb);
            let back = oklch_to_srgb(l, c, h);
            for i in 0..3 {
                assert!(
                    (back[i] as i32 - rgb[i] as i32).abs() <= 2,
                    "roundtrip mismatch for {rgb:?}: got {back:?}"
                );
            }
        }
    }

    #[test]
    fn copic_label_classifies_neutrals_and_hues() {
        assert!(copic_label([248, 250, 252]).starts_with('N'));
        assert!(copic_label([56, 189, 248]).starts_with('B'));
        assert!(copic_label([250, 204, 21]).starts_with('Y'));
    }

    #[test]
    fn hit_test_wheel_matches_rings_and_excludes_center_and_outside() {
        let center = Pos2::new(200.0, 200.0);
        assert!(hit_test_wheel(center, center).is_none());
        assert!(hit_test_wheel(center, Pos2::new(200.0 + OUTER_R + 4.0, 200.0)).is_none());
        let inner_hit = hit_test_wheel(center, Pos2::new(200.0 + INNER_R + 5.0, 200.0));
        let outer_hit = hit_test_wheel(center, Pos2::new(200.0 + OUTER_R - 5.0, 200.0));
        assert!(inner_hit.is_some());
        assert!(outer_hit.is_some());
        assert_ne!(inner_hit, outer_hit);
    }
}
