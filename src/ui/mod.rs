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
use crate::selection::LassoMode;
use crate::shapes::ShapeKind;

use self::presets::{ToolPreset, default_presets};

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
    pub palette_collapsed: bool,
    pub tools_expanded: bool,
    pub colors_expanded: bool,
    #[allow(dead_code)]
    pub wheel_pinned: bool,
    #[allow(dead_code)]
    pub wheel_popup: Option<WheelPopupState>,
    pub color_picker_open: bool,
    pub color_picker_anchor: ColorPickerAnchor,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            presets: default_presets(),
            active_preset: 0,
            last_pen_preset: 0,
            last_hl_preset: 6,
            palette_collapsed: false,
            tools_expanded: false,
            colors_expanded: false,
            wheel_pinned: false,
            wheel_popup: None,
            color_picker_open: false,
            color_picker_anchor: ColorPickerAnchor::CompactPalette,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum UiAction {
    SetPaletteCollapsed(bool),
    ToggleToolsExpanded,
    ToggleColorsExpanded,
    ToggleFullscreen,
    SelectTool(ActiveToolKind),
    SelectShape(ShapeKind),
    SelectPreset(usize),
    TogglePresetKind(usize),
    #[allow(dead_code)]
    TogglePan,
    ToggleLassoMode,
    SetLassoMode(LassoMode),
    ToggleEraserMode,
    SetEraserMode(EraserMode),
    ToggleGrid,
    ToggleZoomLock,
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
