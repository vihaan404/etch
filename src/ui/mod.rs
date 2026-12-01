//! Speed UI modules: Justin Sung–style compact floating palette, Concepts radial wheel,
//! perceptual OKLCH/Copic color picker, custom vector icons, and preset management.

pub mod color_wheel;
pub mod compact_palette;
pub mod icons;
pub mod presets;
pub mod radial_wheel;

use std::time::Instant;

use egui::Pos2;

use crate::eraser::EraserMode;
use crate::selection::{LassoHitMode, LassoMode};
use crate::shapes::ShapeKind;

use self::presets::{
    AHMNI_PRIMARY_COLORS, AHMNI_SECONDARY_COLORS, AHMNI_TERTIARY_COLORS, ToolPreset,
    default_presets,
};

pub const PALETTE_SLOT_COUNT: usize = 16;

pub fn default_palette_colors() -> [[u8; 3]; PALETTE_SLOT_COUNT] {
    let mut out = [[255u8; 3]; PALETTE_SLOT_COUNT];
    for (i, c) in AHMNI_PRIMARY_COLORS.iter().enumerate() {
        out[i] = [c[0], c[1], c[2]];
    }
    for (i, c) in AHMNI_SECONDARY_COLORS.iter().enumerate() {
        out[5 + i] = [c[0], c[1], c[2]];
    }
    for (i, c) in AHMNI_TERTIARY_COLORS.iter().enumerate() {
        out[11 + i] = [c[0], c[1], c[2]];
    }
    out
}

pub fn load_palette_colors(library_root: &std::path::Path) -> [[u8; 3]; PALETTE_SLOT_COUNT] {
    let mut colors = default_palette_colors();
    let path = library_root.join(".etch_palette.txt");
    let Ok(text) = std::fs::read_to_string(path) else {
        return colors;
    };
    for (i, line) in text.lines().take(PALETTE_SLOT_COUNT).enumerate() {
        let s = line.trim().trim_start_matches('#');
        if s.len() == 6
            && let (Ok(r), Ok(g), Ok(b)) = (
                u8::from_str_radix(&s[0..2], 16),
                u8::from_str_radix(&s[2..4], 16),
                u8::from_str_radix(&s[4..6], 16),
            )
        {
            colors[i] = [r, g, b];
        }
    }
    colors
}

pub fn save_palette_colors(library_root: &std::path::Path, colors: &[[u8; 3]; PALETTE_SLOT_COUNT]) {
    let _ = std::fs::create_dir_all(library_root);
    let path = library_root.join(".etch_palette.txt");
    let mut out = String::with_capacity(128);
    for c in colors {
        out.push_str(&format!("#{:02X}{:02X}{:02X}\n", c[0], c[1], c[2]));
    }
    let _ = std::fs::write(path, out);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanvasBg {
    PitchBlack,
    AhmniSlate,
    Charcoal,
}

impl CanvasBg {
    pub fn rgb(self) -> [u8; 3] {
        match self {
            Self::PitchBlack => [0, 0, 0],
            Self::AhmniSlate => [22, 29, 38],
            Self::Charcoal => [20, 21, 24],
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PitchBlack => "Pitch Black (#000000)",
            Self::AhmniSlate => "Ahmni Slate (#161D26)",
            Self::Charcoal => "Justin Charcoal (#141518)",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::PitchBlack => Self::AhmniSlate,
            Self::AhmniSlate => Self::Charcoal,
            Self::Charcoal => Self::PitchBlack,
        }
    }

    pub fn to_u8(self) -> u8 {
        match self {
            Self::PitchBlack => 0,
            Self::AhmniSlate => 1,
            Self::Charcoal => 2,
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::AhmniSlate,
            2 => Self::Charcoal,
            _ => Self::PitchBlack,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveToolKind {
    Select,
    Pen,
    Highlighter,
    Shape,
    Lasso,
    Eraser,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorPickerAnchor {
    CompactPalette,
    RadialWheel,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub struct WheelPopupState {
    pub center_pt: Pos2,
    pub opened_at: Instant,
    pub key_held: bool,
    pub hovered_slot: Option<usize>,
    pub dragged_to_slot: bool,
}

pub struct UiState {
    pub presets: [ToolPreset; 8],
    pub active_preset: usize,
    pub last_pen_preset: usize,
    pub last_hl_preset: usize,
    pub palette_colors: [[u8; 3]; PALETTE_SLOT_COUNT],
    pub active_palette_slot: Option<usize>,
    pub palette_collapsed: bool,
    pub tools_expanded: bool,
    pub colors_expanded: bool,
    #[allow(dead_code)]
    pub wheel_pinned: bool,
    #[allow(dead_code)]
    pub wheel_popup: Option<WheelPopupState>,
    pub color_picker_open: bool,
    pub color_picker_anchor: ColorPickerAnchor,
    pub renaming_title: Option<String>,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            presets: default_presets(),
            active_preset: 0,
            last_pen_preset: 0,
            last_hl_preset: 6,
            palette_colors: default_palette_colors(),
            active_palette_slot: Some(4), // Pure White
            palette_collapsed: false,
            tools_expanded: false,
            colors_expanded: false,
            wheel_pinned: false,
            wheel_popup: None,
            color_picker_open: false,
            color_picker_anchor: ColorPickerAnchor::CompactPalette,
            renaming_title: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum UiAction {
    SetMaxFps(crate::storage::MaxFps),
    SetPaletteCollapsed(bool),
    ToggleToolsExpanded,
    ToggleColorsExpanded,
    ToggleFullscreen,
    WindowDrag,
    WindowMinimize,
    WindowToggleMaximize,
    WindowClose,
    StartRenameTitle,
    CommitRenameTitle,
    CancelRenameTitle,
    SelectPaletteSlot(usize),
    EditPaletteSlot(usize),
    ResetPaletteSlot,
    SelectTool(ActiveToolKind),
    SelectShape(ShapeKind),
    SelectPreset(usize),
    TogglePresetKind(usize),
    #[allow(dead_code)]
    TogglePan,
    ToggleLassoMode,
    SetLassoMode(LassoMode),
    SelectSingleLasso,
    SelectMultiLasso,
    #[allow(dead_code)]
    ToggleMultiLasso,
    SetLassoHitMode(LassoHitMode),
    ToggleLassoHitMode,
    ToggleMultiRotateMode,
    ToggleEraserMode,
    SetEraserMode(EraserMode),
    ToggleGrid,
    ToggleZoomLock,
    ToggleTouchscreenPad,
    CycleCanvasBg,
    SetZoomPercent(f64),
    ToggleColorPicker(ColorPickerAnchor),
    CloseColorPicker,
    SetColorRgb([u8; 3]),
    SetWidthPt(f32),
    ScaleActiveWidth(f32),
    SetActiveSmoothing(f32),
    SetActiveOpacity(u8),
    ZoomToFit,
    Undo,
    Redo,
    OpenGallery,
    OpenExportModal,
}
