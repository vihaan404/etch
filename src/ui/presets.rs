//! Tool presets, quick width values, and high-contrast ink palettes for Etch.

use crate::ink::InkKind;

pub const PEN_WIDTH_RANGE: (f32, f32) = (0.5, 24.0);
pub const HIGHLIGHTER_WIDTH_RANGE: (f32, f32) = (6.0, 64.0);
pub const ERASER_WIDTH_RANGE: (f32, f32) = (4.0, 64.0);

pub const PEN_WIDTH_PRESETS: [f32; 6] = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
pub const HIGHLIGHTER_WIDTH_PRESETS: [f32; 6] = [12.0, 20.0, 28.0, 36.0, 42.0, 56.0];
pub const ERASER_WIDTH_PRESETS: [f32; 6] = [8.0, 14.0, 20.0, 28.0, 40.0, 56.0];

/// 16 curated dark-mode study colors (Row 1: 5 primary, Row 2: 6 rich accents, Row 3: 5 soft tones).
/// Every slot is customizable via right-click or clicking an active slot again.
pub const AHMNI_PRIMARY_COLORS: [[u8; 4]; 5] = [
    [255, 79, 139, 255],  // Hot Pink
    [255, 212, 0, 255],   // Bright Yellow
    [74, 222, 128, 255],  // Mint Green
    [56, 189, 248, 255],  // Bright Cyan
    [255, 255, 255, 255], // Pure White
];

pub const AHMNI_SECONDARY_COLORS: [[u8; 4]; 6] = [
    [0, 136, 255, 255],   // Electric Blue
    [251, 146, 60, 255],  // Warm Orange
    [192, 132, 252, 255], // Vivid Violet
    [248, 113, 113, 255], // Coral Red
    [45, 212, 191, 255],  // Teal
    [163, 230, 53, 255],  // Lime
];

pub const AHMNI_TERTIARY_COLORS: [[u8; 4]; 5] = [
    [253, 230, 138, 255], // Soft Cream Gold
    [251, 182, 206, 255], // Pastel Rose
    [147, 197, 253, 255], // Ice Blue
    [167, 243, 208, 255], // Soft Seafoam
    [148, 163, 184, 255], // Cool Slate Gray
];

/// Full 12-color palette (used by lasso recolor bar and presets).
pub const COMPACT_PALETTE_COLORS: [[u8; 4]; 12] = [
    [255, 255, 255, 255], // Pure White
    [56, 189, 248, 255],  // Cyan
    [255, 212, 0, 255],   // Bright Yellow
    [255, 79, 139, 255],  // Hot Pink
    [56, 229, 27, 255],   // Neon Green
    [251, 146, 60, 255],  // Orange
    [192, 132, 252, 255], // Violet
    [0, 136, 255, 255],   // Electric Blue
    [248, 113, 113, 255], // Crimson Red
    [45, 212, 191, 255],  // Teal
    [163, 230, 53, 255],  // Lime
    [148, 163, 184, 255], // Slate Gray
];

/// Quick marker colors for the lasso recolor bar when selection is all highlighters.
pub const HIGHLIGHTER_QUICK_COLORS: [[u8; 4]; 5] = [
    [253, 224, 71, 255],  // Yellow
    [134, 239, 172, 255], // Green
    [249, 168, 212, 255], // Pink
    [125, 211, 252, 255], // Blue
    [253, 186, 116, 255], // Orange
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToolPreset {
    pub kind: InkKind,
    /// Straight RGBA8 color (`color[3]` encodes opacity `38..=255`).
    pub color: [u8; 4],
    /// Stroke width in logical points at the current zoom.
    pub width_pt: f32,
    /// Input stabilization in `0.0..=1.0`.
    pub smoothing: f32,
}

impl ToolPreset {
    pub fn opacity_percent(&self) -> u8 {
        ((self.color[3] as f32 / 255.0) * 100.0).round().clamp(15.0, 100.0) as u8
    }

    pub fn set_opacity_percent(&mut self, pct: u8) {
        let clamped = pct.clamp(15, 100);
        self.color[3] = ((clamped as f32 / 100.0) * 255.0).round().clamp(38.0, 255.0) as u8;
    }

    /// Updates RGB while preserving the slot's current opacity.
    pub fn set_rgb(&mut self, rgb: [u8; 3]) {
        self.color[0] = rgb[0];
        self.color[1] = rgb[1];
        self.color[2] = rgb[2];
    }

    pub fn width_range(&self) -> (f32, f32) {
        match self.kind {
            InkKind::Pen => PEN_WIDTH_RANGE,
            InkKind::Highlighter => HIGHLIGHTER_WIDTH_RANGE,
        }
    }

    pub fn format_width(&self) -> String {
        if (self.width_pt - self.width_pt.round()).abs() < 0.05 {
            format!("{:.0}", self.width_pt)
        } else {
            format!("{:.1}", self.width_pt)
        }
    }
}

pub fn default_presets() -> [ToolPreset; 8] {
    [
        ToolPreset {
            kind: InkKind::Pen,
            color: COMPACT_PALETTE_COLORS[0], // White
            width_pt: 2.0,
            smoothing: 0.25,
        },
        ToolPreset {
            kind: InkKind::Pen,
            color: COMPACT_PALETTE_COLORS[1], // Cyan
            width_pt: 2.0,
            smoothing: 0.25,
        },
        ToolPreset {
            kind: InkKind::Pen,
            color: COMPACT_PALETTE_COLORS[2], // Yellow
            width_pt: 2.0,
            smoothing: 0.25,
        },
        ToolPreset {
            kind: InkKind::Pen,
            color: COMPACT_PALETTE_COLORS[3], // Coral Pink
            width_pt: 2.0,
            smoothing: 0.25,
        },
        ToolPreset {
            kind: InkKind::Pen,
            color: COMPACT_PALETTE_COLORS[4], // Mint Green
            width_pt: 2.0,
            smoothing: 0.25,
        },
        ToolPreset {
            kind: InkKind::Pen,
            color: COMPACT_PALETTE_COLORS[5], // Orange
            width_pt: 4.0,
            smoothing: 0.30,
        },
        ToolPreset {
            kind: InkKind::Highlighter,
            color: HIGHLIGHTER_QUICK_COLORS[2], // Pink heading highlighter
            width_pt: 42.0,
            smoothing: 0.35,
        },
        ToolPreset {
            kind: InkKind::Highlighter,
            color: HIGHLIGHTER_QUICK_COLORS[0], // Yellow highlighter
            width_pt: 24.0,
            smoothing: 0.35,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_presets_cover_pens_and_highlighters() {
        let presets = default_presets();
        assert_eq!(presets.len(), 8);
        assert_eq!(presets[0].kind, InkKind::Pen);
        assert_eq!(presets[6].kind, InkKind::Highlighter);
        assert_eq!(presets[7].kind, InkKind::Highlighter);
        assert!(presets[0].width_pt >= PEN_WIDTH_RANGE.0 && presets[0].width_pt <= PEN_WIDTH_RANGE.1);
        assert!(
            presets[6].width_pt >= HIGHLIGHTER_WIDTH_RANGE.0
                && presets[6].width_pt <= HIGHLIGHTER_WIDTH_RANGE.1
        );
    }

    #[test]
    fn pen_width_presets_fit_inside_pen_width_range() {
        for &w in &PEN_WIDTH_PRESETS {
            assert!(w >= PEN_WIDTH_RANGE.0 && w <= PEN_WIDTH_RANGE.1);
        }
    }

    #[test]
    fn opacity_roundtrip_and_rgb_preserve_alpha() {
        let mut p = default_presets()[0];
        p.set_opacity_percent(50);
        assert!((49..=51).contains(&p.opacity_percent()));
        let alpha_before = p.color[3];
        p.set_rgb([10, 20, 30]);
        assert_eq!(p.color, [10, 20, 30, alpha_before]);
    }
}
