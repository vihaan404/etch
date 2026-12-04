//! Dark Concepts-inspired Folder & Visual Thumbnail Gallery View.
//!
//! Layout modeled on `references/concepts_gallery_folders.jpg`:
//! - Left sidebar: library header, real local folders with mini thumbnail previews & counts,
//!   inline `+ New Folder`, and folder rename/delete actions.
//! - Main canvas grid: folder title, sort toggle (`Date Updated`, `Name`), search filter,
//!   responsive visual thumbnail cards with instant open, hover/context actions
//!   (Rename, Duplicate, Export PNG, Move, Delete), and a bottom floating `+ New Drawing` pill.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::thread;

use egui::{
    Color32, ColorImage, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, TextureHandle,
    TextureOptions, Vec2,
};

use crate::storage::{
    EtchSummary, FolderEntry, SortMode, THUMB_HEIGHT, THUMB_WIDTH, format_unix_date,
};

const SIDEBAR_BG: Color32 = Color32::from_rgb(15, 15, 17);
const MAIN_BG: Color32 = Color32::from_rgb(9, 9, 11);
const CARD_BG: Color32 = Color32::from_rgb(20, 20, 23);
const ROW_SELECTED: Color32 = Color32::from_rgb(31, 32, 36);
const ROW_HOVER: Color32 = Color32::from_rgb(24, 24, 28);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(34, 35, 40);
const ACCENT_CYAN: Color32 = Color32::from_rgb(228, 230, 236);
const FG_PRIMARY: Color32 = Color32::from_rgb(242, 243, 246);
const FG_MUTED: Color32 = Color32::from_rgb(144, 146, 154);
const FG_DIM: Color32 = Color32::from_rgb(94, 96, 104);
const DANGER_RED: Color32 = Color32::from_rgb(244, 63, 94);

#[derive(Debug, Clone)]
pub enum GalleryAction {
    SelectFolder(PathBuf),
    CreateFolder(String),
    RenameFolder(PathBuf, String),
    DeleteFolder(PathBuf),
    OpenCanvas(PathBuf),
    CreateCanvas(PathBuf),
    RenameCanvas(PathBuf, String),
    DuplicateCanvas(PathBuf),
    MoveCanvas(PathBuf, PathBuf),
    DeleteCanvas(PathBuf),
    ExportCanvasPng(PathBuf),
    OpenInExplorer(PathBuf),
    ResumeActiveCanvas,
    SetSort(SortMode),
}

#[derive(Debug, Clone)]
enum GalleryModal {
    NewFolder { input: String },
    RenameFolder { path: PathBuf, input: String },
    DeleteFolder { path: PathBuf, name: String, count: usize },
    RenameCanvas { path: PathBuf, input: String },
    DeleteCanvas { path: PathBuf, name: String },
}

const MAX_THUMBS_PER_FRAME: usize = 4;
const MAX_FOLDER_THUMBS_PER_FRAME: usize = 4;
const MAX_RESIDENT_THUMBS: usize = 96;
const MAX_RESIDENT_FOLDER_THUMBS: usize = 48;
/// Reject malformed/oversized thumbnail PNGs before decoding or uploading to GPU.
const MAX_THUMB_DIM: u32 = 2048;

struct CachedThumb {
    modified_secs: u64,
    thumb_len: usize,
    last_used_frame: u64,
    handle: Option<TextureHandle>,
}

struct CachedFolderThumb {
    last_used_frame: u64,
    handle: Option<TextureHandle>,
}

struct AsyncScanResult {
    generation: u64,
    folders: Vec<FolderEntry>,
    selected: Option<PathBuf>,
    canvases: Vec<EtchSummary>,
}

pub struct GalleryState {
    pub library_root: PathBuf,
    pub folders: Vec<FolderEntry>,
    pub selected_folder: Option<PathBuf>,
    pub canvases: Vec<EtchSummary>,
    pub sort_mode: SortMode,
    pub search_query: String,
    modal: Option<GalleryModal>,
    thumbs: HashMap<PathBuf, CachedThumb>,
    folder_thumbs: HashMap<PathBuf, CachedFolderThumb>,
    frame_seq: u64,
    scan_generation: u64,
    scan_rx: Option<Receiver<AsyncScanResult>>,
}

impl GalleryState {
    pub fn new(library_root: PathBuf) -> Self {
        Self {
            library_root,
            folders: Vec::new(),
            selected_folder: None,
            canvases: Vec::new(),
            sort_mode: SortMode::UpdatedDesc,
            search_query: String::new(),
            modal: None,
            thumbs: HashMap::new(),
            folder_thumbs: HashMap::new(),
            frame_seq: 0,
            scan_generation: 0,
            scan_rx: None,
        }
    }

    pub fn has_modal_open(&self) -> bool {
        self.modal.is_some()
    }

    pub fn close_modal(&mut self) {
        self.modal = None;
    }

    /// Re-scans folders and canvases synchronously on disk (used during startup/CLI init).
    pub fn refresh(&mut self) {
        self.scan_generation = self.scan_generation.wrapping_add(1);
        self.scan_rx = None;
        let (folders, selected, canvases) = crate::storage::list_folders_with_selected(
            &self.library_root,
            self.selected_folder.as_deref(),
            self.sort_mode,
        );
        self.folders = folders;
        self.selected_folder = selected;
        self.canvases = canvases;
        self.folder_thumbs.clear();
    }

    /// Re-scans folders and canvases off-thread so Gallery entry / folder switches stay instant.
    pub fn refresh_async(&mut self, on_done: impl Fn() + Send + 'static) {
        self.scan_generation = self.scan_generation.wrapping_add(1);
        let generation = self.scan_generation;
        let root = self.library_root.clone();
        let selected = self.selected_folder.clone();
        let sort_mode = self.sort_mode;
        let (tx, rx) = mpsc::channel();
        self.scan_rx = Some(rx);

        let _ = thread::Builder::new()
            .name("etch-gallery-scan".to_owned())
            .spawn(move || {
                let (folders, selected, canvases) = crate::storage::list_folders_with_selected(
                    &root,
                    selected.as_deref(),
                    sort_mode,
                );
                let _ = tx.send(AsyncScanResult {
                    generation,
                    folders,
                    selected,
                    canvases,
                });
                on_done();
            });
    }

    /// Applies any completed background scan whose generation matches the latest request.
    pub fn poll_async_refresh(&mut self) -> bool {
        let Some(rx) = &self.scan_rx else {
            return false;
        };
        match rx.try_recv() {
            Ok(res) => {
                self.scan_rx = None;
                if res.generation == self.scan_generation {
                    self.folders = res.folders;
                    self.selected_folder = res.selected;
                    self.canvases = res.canvases;
                    // Re-apply current sort mode in case the user toggled Sort while scan was in flight.
                    crate::storage::sort_canvases(&mut self.canvases, self.sort_mode);
                    self.folder_thumbs.clear();
                    return true;
                }
                false
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.scan_rx = None;
                false
            }
            Err(mpsc::TryRecvError::Empty) => false,
        }
    }

    pub fn invalidate_thumb(&mut self, path: &Path) {
        self.thumbs.remove(path);
    }

    fn evict_stale_thumbs(&mut self) {
        let current = self.frame_seq;
        if self.thumbs.len() > MAX_RESIDENT_THUMBS {
            let mut evictable: Vec<(u64, PathBuf)> = self
                .thumbs
                .iter()
                .filter(|(_, c)| c.last_used_frame < current)
                .map(|(p, c)| (c.last_used_frame, p.clone()))
                .collect();
            if !evictable.is_empty() {
                evictable.sort_unstable_by_key(|(f, _)| *f);
                let to_drop = self.thumbs.len().saturating_sub(MAX_RESIDENT_THUMBS);
                for (_, path) in evictable.into_iter().take(to_drop) {
                    self.thumbs.remove(&path);
                }
            }
        }
        if self.folder_thumbs.len() > MAX_RESIDENT_FOLDER_THUMBS {
            let mut evictable: Vec<(u64, PathBuf)> = self
                .folder_thumbs
                .iter()
                .filter(|(_, c)| c.last_used_frame < current)
                .map(|(p, c)| (c.last_used_frame, p.clone()))
                .collect();
            if !evictable.is_empty() {
                evictable.sort_unstable_by_key(|(f, _)| *f);
                let to_drop = self
                    .folder_thumbs
                    .len()
                    .saturating_sub(MAX_RESIDENT_FOLDER_THUMBS);
                for (_, path) in evictable.into_iter().take(to_drop) {
                    self.folder_thumbs.remove(&path);
                }
            }
        }
    }
}

/// Checks PNG IHDR dimensions before full decode so malformed/oversized thumbnails can never
/// trigger OOM allocations or exceed GPU texture limits.
fn decode_thumbnail_png(bytes: &[u8]) -> Option<ColorImage> {
    let reader = png::Decoder::new(std::io::Cursor::new(bytes))
        .read_info()
        .ok()?;
    let info = reader.info();
    if info.width == 0
        || info.height == 0
        || info.width > MAX_THUMB_DIM
        || info.height > MAX_THUMB_DIM
    {
        return None;
    }
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 || w > MAX_THUMB_DIM || h > MAX_THUMB_DIM {
        return None;
    }
    Some(ColorImage::from_rgba_unmultiplied(
        [w as usize, h as usize],
        &rgba,
    ))
}

fn get_or_upload_thumb_budgeted(
    thumbs: &mut HashMap<PathBuf, CachedThumb>,
    ctx: &egui::Context,
    summary: &EtchSummary,
    frame_seq: u64,
    decode_budget: &mut usize,
    needs_more_frames: &mut bool,
) -> Option<TextureHandle> {
    if let Some(cached) = thumbs.get_mut(&summary.path)
        && cached.modified_secs == summary.meta.modified_secs
        && cached.thumb_len == summary.thumb_png.len()
    {
        cached.last_used_frame = frame_seq;
        return cached.handle.clone();
    }
    if summary.thumb_png.is_empty() {
        return None;
    }
    if *decode_budget == 0 {
        *needs_more_frames = true;
        return None;
    }
    *decode_budget -= 1;
    let handle = decode_thumbnail_png(&summary.thumb_png).map(|color_image| {
        ctx.load_texture(
            format!("etch_thumb_{}", summary.path.display()),
            color_image,
            TextureOptions::LINEAR,
        )
    });
    // Cache both successes and decode failures (`None`) so corrupted previews never spin repaints.
    thumbs.insert(
        summary.path.clone(),
        CachedThumb {
            modified_secs: summary.meta.modified_secs,
            thumb_len: summary.thumb_png.len(),
            last_used_frame: frame_seq,
            handle: handle.clone(),
        },
    );
    handle
}

fn get_or_upload_folder_thumb_budgeted(
    folder_thumbs: &mut HashMap<PathBuf, CachedFolderThumb>,
    ctx: &egui::Context,
    folder: &FolderEntry,
    frame_seq: u64,
    decode_budget: &mut usize,
    needs_more_frames: &mut bool,
) -> Option<TextureHandle> {
    if let Some(cached) = folder_thumbs.get_mut(&folder.path) {
        cached.last_used_frame = frame_seq;
        return cached.handle.clone();
    }
    let bytes = folder.preview_thumb_png.as_deref()?;
    if *decode_budget == 0 {
        *needs_more_frames = true;
        return None;
    }
    *decode_budget -= 1;
    let handle = decode_thumbnail_png(bytes).map(|color_image| {
        ctx.load_texture(
            format!("etch_fthumb_{}", folder.path.display()),
            color_image,
            TextureOptions::LINEAR,
        )
    });
    folder_thumbs.insert(
        folder.path.clone(),
        CachedFolderThumb {
            last_used_frame: frame_seq,
            handle: handle.clone(),
        },
    );
    handle
}

pub fn show_gallery(
    ui: &mut egui::Ui,
    state: &mut GalleryState,
    active_canvas_path: Option<&Path>,
) -> Option<GalleryAction> {
    state.poll_async_refresh();
    state.frame_seq = state.frame_seq.wrapping_add(1);
    let frame_seq = state.frame_seq;
    let ctx = ui.ctx().clone();
    let mut action: Option<GalleryAction> = None;
    let mut needs_more_frames = false;
    let mut folder_budget = MAX_FOLDER_THUMBS_PER_FRAME;

    // ── Left Sidebar: Real Local Folders ─────────────────────────────────────
    egui::Panel::left("etch_gallery_sidebar")
        .resizable(false)
        .exact_size(236.0)
        .frame(
            egui::Frame::NONE
                .fill(SIDEBAR_BG)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .inner_margin(egui::Margin::symmetric(12, 14)),
        )
        .show(ui, |ui| {
            // App title + Device header
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Etch")
                        .font(FontId::proportional(17.0))
                        .strong()
                        .color(FG_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new("Local")
                            .font(FontId::monospace(10.5))
                            .color(ACCENT_CYAN),
                    );
                });
            });
            ui.add_space(4.0);
            ui.label(
                RichText::new("Local Library")
                    .font(FontId::proportional(11.0))
                    .color(FG_DIM),
            )
            .on_hover_text(state.library_root.to_string_lossy().to_string());
            ui.add_space(14.0);

            ui.label(
                RichText::new("FOLDERS")
                    .font(FontId::proportional(10.5))
                    .strong()
                    .color(FG_DIM),
            );
            ui.add_space(6.0);

            egui::ScrollArea::vertical()
                .id_salt("etch_folder_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(0.0, 4.0);

                    for folder in &state.folders {
                        let is_selected = state
                            .selected_folder
                            .as_ref()
                            .is_some_and(|p| p == &folder.path);
                        let row_h = 40.0;
                        let (row_rect, resp) = ui.allocate_exact_size(
                            Vec2::new(ui.available_width(), row_h),
                            Sense::click(),
                        );
                        let folder_tex = if ui.is_rect_visible(row_rect) {
                            get_or_upload_folder_thumb_budgeted(
                                &mut state.folder_thumbs,
                                &ctx,
                                folder,
                                frame_seq,
                                &mut folder_budget,
                                &mut needs_more_frames,
                            )
                        } else {
                            None
                        };
                        let painter = ui.painter();

                        let bg = if is_selected {
                            ROW_SELECTED
                        } else if resp.hovered() {
                            ROW_HOVER
                        } else {
                            Color32::TRANSPARENT
                        };
                        painter.rect_filled(row_rect, 7.0, bg);
                        if is_selected {
                            let accent_bar = Rect::from_min_size(
                                Pos2::new(row_rect.min.x + 1.0, row_rect.min.y + 8.0),
                                Vec2::new(3.0, row_h - 16.0),
                            );
                            painter.rect_filled(accent_bar, 1.5, ACCENT_CYAN);
                        }

                        // Mini folder thumbnail preview (36×24)
                        let thumb_rect = Rect::from_min_size(
                            Pos2::new(row_rect.min.x + 10.0, row_rect.center().y - 12.0),
                            Vec2::new(36.0, 24.0),
                        );
                        painter.rect_filled(thumb_rect, 4.0, Color32::from_rgb(8, 10, 14));
                        if let Some(tex) = &folder_tex {
                            painter.image(
                                tex.id(),
                                thumb_rect,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                Color32::WHITE,
                            );
                        } else {
                            // Minimalist folder outline
                            let r = thumb_rect.shrink(6.0);
                            painter.rect_stroke(
                                r,
                                2.0,
                                Stroke::new(1.0, FG_DIM),
                                egui::StrokeKind::Inside,
                            );
                        }
                        painter.rect_stroke(
                            thumb_rect,
                            4.0,
                            Stroke::new(1.0, BORDER_SUBTLE),
                            egui::StrokeKind::Inside,
                        );

                        // Folder name
                        let name_x = thumb_rect.max.x + 10.0;
                        let count_str = folder.canvas_count.to_string();
                        painter.text(
                            Pos2::new(name_x, row_rect.center().y),
                            egui::Align2::LEFT_CENTER,
                            truncate_label(&folder.name, 16),
                            FontId::proportional(13.0),
                            if is_selected { FG_PRIMARY } else { FG_MUTED },
                        );
                        painter.text(
                            Pos2::new(row_rect.max.x - 10.0, row_rect.center().y),
                            egui::Align2::RIGHT_CENTER,
                            count_str,
                            FontId::monospace(10.5),
                            FG_DIM,
                        );

                        if resp.clicked() {
                            action = Some(GalleryAction::SelectFolder(folder.path.clone()));
                            resp.surrender_focus();
                        }

                        resp.context_menu(|ui| {
                            if ui.button("Rename Folder").clicked() {
                                state.modal = Some(GalleryModal::RenameFolder {
                                    path: folder.path.clone(),
                                    input: folder.name.clone(),
                                });
                                ui.close();
                            }
                            if ui.button("Open in Explorer").clicked() {
                                action = Some(GalleryAction::OpenInExplorer(folder.path.clone()));
                                ui.close();
                            }
                            ui.separator();
                            if ui
                                .button(RichText::new("Delete Folder").color(DANGER_RED))
                                .clicked()
                            {
                                state.modal = Some(GalleryModal::DeleteFolder {
                                    path: folder.path.clone(),
                                    name: folder.name.clone(),
                                    count: folder.canvas_count,
                                });
                                ui.close();
                            }
                        });
                    }

                    ui.add_space(8.0);
                    let new_folder_btn = egui::Button::new(
                        RichText::new("+  New Folder")
                            .font(FontId::proportional(13.0))
                            .color(FG_MUTED),
                    )
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(7))
                    .min_size(Vec2::new(ui.available_width(), 34.0));
                    let nf_resp = ui.add(new_folder_btn);
                    if nf_resp.clicked() {
                        state.modal = Some(GalleryModal::NewFolder {
                            input: String::new(),
                        });
                        nf_resp.surrender_focus();
                    }
                });
        });

    // ── Main Content Area: Header + Thumbnail Card Grid ──────────────────────
    egui::CentralPanel::default()
        .frame(
            egui::Frame::NONE
                .fill(MAIN_BG)
                .inner_margin(egui::Margin {
                    left: 28,
                    right: 28,
                    top: 40,
                    bottom: 22,
                }),
        )
        .show(ui, |ui| {
            let folder_name = state
                .selected_folder
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("All Drawings")
                .to_owned();

            // Top row: Folder Title + Resume button (if a canvas is active)
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new(&folder_name)
                            .font(FontId::proportional(24.0))
                            .strong()
                            .color(FG_PRIMARY),
                    );
                    let count = state.canvases.len();
                    let sub = if count == 1 {
                        "1 drawing".to_owned()
                    } else {
                        format!("{count} drawings")
                    };
                    ui.label(
                        RichText::new(sub)
                            .font(FontId::proportional(12.0))
                            .color(FG_DIM),
                    );
                });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(active) = active_canvas_path {
                        let title = active
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("Canvas");
                        let resume_btn = egui::Button::new(
                            RichText::new(format!("Resume: {}  >", truncate_label(title, 20)))
                                .font(FontId::proportional(12.5))
                                .strong()
                                .color(Color32::from_rgb(10, 18, 28)),
                        )
                        .fill(ACCENT_CYAN)
                        .corner_radius(CornerRadius::same(8))
                        .min_size(Vec2::new(0.0, 30.0));
                        let r = ui.add(resume_btn);
                        if r.clicked() {
                            action = Some(GalleryAction::ResumeActiveCanvas);
                            r.surrender_focus();
                        }
                    }

                    if let Some(folder) = &state.selected_folder {
                        let exp_btn = egui::Button::new(
                            RichText::new("Open Folder")
                                .font(FontId::proportional(12.0))
                                .color(FG_MUTED),
                        )
                        .fill(CARD_BG)
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(7))
                        .min_size(Vec2::new(0.0, 30.0));
                        let r = ui.add(exp_btn);
                        if r.clicked() {
                            action = Some(GalleryAction::OpenInExplorer(folder.clone()));
                            r.surrender_focus();
                        }
                    }
                });
            });

            ui.add_space(12.0);

            // Controls bar: Sort pill + Search filter
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(10.0, 0.0);
                let sort_btn = egui::Button::new(
                    RichText::new(state.sort_mode.label())
                        .font(FontId::proportional(12.0))
                        .color(FG_PRIMARY),
                )
                .fill(CARD_BG)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(7))
                .min_size(Vec2::new(158.0, 28.0));
                let s_resp = ui
                    .add(sort_btn)
                    .on_hover_text("Click to cycle sort order");
                if s_resp.clicked() {
                    action = Some(GalleryAction::SetSort(state.sort_mode.next()));
                    s_resp.surrender_focus();
                }

                // Subtle search box
                egui::Frame::NONE
                    .fill(CARD_BG)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(egui::Margin::symmetric(10, 4))
                    .show(ui, |ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut state.search_query)
                                .hint_text("Filter drawings...")
                                .desired_width(180.0)
                                .frame(egui::Frame::NONE)
                                .font(FontId::proportional(12.0)),
                        );
                    });
            });

            ui.add_space(16.0);

            // Filter canvases
            let query = state.search_query.trim().to_lowercase();
            let visible_indices: Vec<usize> = state
                .canvases
                .iter()
                .enumerate()
                .filter(|(_, c)| query.is_empty() || c.name.to_lowercase().contains(&query))
                .map(|(i, _)| i)
                .collect();

            if state.selected_folder.is_none() {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new("Create a folder on the left to start organizing your mindmaps.")
                            .font(FontId::proportional(14.0))
                            .color(FG_MUTED),
                    );
                });
            } else if visible_indices.is_empty() {
                ui.centered_and_justified(|ui| {
                    let msg = if query.is_empty() {
                        "No drawings in this folder yet. Click \"+ New Drawing\" below to start."
                    } else {
                        "No drawings match your filter."
                    };
                    ui.label(
                        RichText::new(msg)
                            .font(FontId::proportional(14.0))
                            .color(FG_MUTED),
                    );
                });
            } else {
                // Virtualized responsive thumbnail grid: only lays out & decodes visible rows.
                let avail_w = ui.available_width();
                let gap = 16.0f32;
                let row_gap = 18.0f32;
                let cols = ((avail_w + gap) / 236.0).floor().max(2.0) as usize;
                let card_w = ((avail_w - gap * (cols as f32 - 1.0)) / cols as f32).floor();
                let thumb_h = (card_w * (THUMB_HEIGHT as f32 / THUMB_WIDTH as f32)).round();
                let card_h = thumb_h + 44.0;
                let card_rows = visible_indices.len().div_ceil(cols);
                let total_rows = card_rows + 1; // +1 bottom breathing-room row for `+ New Drawing` pill
                let mut thumb_budget = MAX_THUMBS_PER_FRAME;

                // Set `item_spacing.y` on a scoped parent BEFORE `show_rows` so egui's virtual
                // scroll stride matches the actual rendered row spacing without jumping.
                ui.scope(|ui| {
                    ui.spacing_mut().item_spacing.y = row_gap;
                    egui::ScrollArea::vertical()
                        .id_salt("etch_gallery_grid_scroll")
                        .auto_shrink([false, false])
                        .show_rows(ui, card_h, total_rows, |ui, row_range| {
                            for row_idx in row_range.clone() {
                                if row_idx >= card_rows {
                                    ui.allocate_space(Vec2::new(1.0, card_h));
                                    continue;
                                }
                                let start = row_idx * cols;
                                let end = (start + cols).min(visible_indices.len());
                                let row_chunk = &visible_indices[start..end];
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(gap, 0.0);
                                    for &idx in row_chunk {
                                        let summary = &state.canvases[idx];
                                        let tex = get_or_upload_thumb_budgeted(
                                            &mut state.thumbs,
                                            &ctx,
                                            summary,
                                            frame_seq,
                                            &mut thumb_budget,
                                            &mut needs_more_frames,
                                        );
                                        let is_open = active_canvas_path
                                            .is_some_and(|p| p == summary.path.as_path());
                                        if let Some(card_act) = draw_canvas_card(
                                            ui,
                                            summary,
                                            tex.as_ref(),
                                            card_w,
                                            thumb_h,
                                            is_open,
                                            &state.folders,
                                            &mut state.modal,
                                        ) {
                                            action = Some(card_act);
                                        }
                                    }
                                });
                            }
                            // Prefetch 1 row below viewport if decode budget remains.
                            if thumb_budget > 0 && row_range.end < card_rows {
                                let start = row_range.end * cols;
                                let end = (start + cols).min(visible_indices.len());
                                for &idx in &visible_indices[start..end] {
                                    if thumb_budget == 0 {
                                        break;
                                    }
                                    let summary = &state.canvases[idx];
                                    let mut dummy = false;
                                    let _ = get_or_upload_thumb_budgeted(
                                        &mut state.thumbs,
                                        &ctx,
                                        summary,
                                        frame_seq,
                                        &mut thumb_budget,
                                        &mut dummy,
                                    );
                                }
                            }
                        });
                });
                state.evict_stale_thumbs();
            }
            if needs_more_frames {
                ctx.request_repaint();
            }
        });

    // ── Bottom Floating "+ New Drawing" Primary CTA Pill ─────────────────────
    if let Some(folder) = &state.selected_folder {
        egui::Area::new(egui::Id::unique("etch_gallery_new_drawing_pill"))
            .anchor(egui::Align2::CENTER_BOTTOM, Vec2::new(118.0, -22.0))
            .fade_in(false)
            .show(&ctx, |ui| {
                let btn = egui::Button::new(
                    RichText::new("+   New Drawing")
                        .font(FontId::proportional(13.5))
                        .strong()
                        .color(Color32::from_rgb(12, 13, 16)),
                )
                .fill(Color32::from_rgb(238, 240, 244))
                .stroke(Stroke::NONE)
                .corner_radius(CornerRadius::same(20))
                .min_size(Vec2::new(172.0, 40.0));
                let resp = ui.add(btn);
                if resp.clicked() {
                    action = Some(GalleryAction::CreateCanvas(folder.clone()));
                    resp.surrender_focus();
                }
            });
    }

    // ── Modals (Create / Rename / Delete confirmation) ───────────────────────
    if let Some(modal_act) = show_gallery_modal(&ctx, &mut state.modal) {
        action = Some(modal_act);
    }

    action
}

#[allow(clippy::too_many_arguments)]
fn draw_canvas_card(
    ui: &mut egui::Ui,
    summary: &EtchSummary,
    texture: Option<&TextureHandle>,
    card_w: f32,
    thumb_h: f32,
    is_open: bool,
    all_folders: &[FolderEntry],
    modal_out: &mut Option<GalleryModal>,
) -> Option<GalleryAction> {
    let mut action = None;
    let total_h = thumb_h + 44.0;
    let (card_rect, resp) = ui.allocate_exact_size(Vec2::new(card_w, total_h), Sense::click());
    let painter = ui.painter();

    let thumb_rect = Rect::from_min_size(card_rect.min, Vec2::new(card_w, thumb_h));
    let bg = summary.meta.canvas_bg.rgb();
    painter.rect_filled(thumb_rect, 8.0, Color32::from_rgb(bg[0], bg[1], bg[2]));

    if let Some(tex) = texture {
        painter.image(
            tex.id(),
            thumb_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
    }

    let border_col = if resp.hovered() {
        ACCENT_CYAN
    } else if is_open {
        Color32::from_rgb(56, 130, 175)
    } else {
        BORDER_SUBTLE
    };
    let border_w = if resp.hovered() || is_open { 1.4 } else { 1.0 };
    painter.rect_stroke(
        thumb_rect,
        8.0,
        Stroke::new(border_w, border_col),
        egui::StrokeKind::Inside,
    );

    if is_open {
        let pill = Rect::from_min_size(
            Pos2::new(thumb_rect.min.x + 8.0, thumb_rect.min.y + 8.0),
            Vec2::new(42.0, 18.0),
        );
        painter.rect_filled(pill, 5.0, Color32::from_rgba_unmultiplied(12, 22, 34, 220));
        painter.rect_stroke(pill, 5.0, Stroke::new(1.0, ACCENT_CYAN), egui::StrokeKind::Inside);
        painter.text(
            pill.center(),
            egui::Align2::CENTER_CENTER,
            "Open",
            FontId::proportional(10.0),
            ACCENT_CYAN,
        );
    }

    // Title & Last Updated metadata below thumbnail
    let title_pos = Pos2::new(card_rect.min.x + 2.0, thumb_rect.max.y + 8.0);
    let max_chars = ((card_w / 7.2) as usize).max(12);
    painter.text(
        title_pos,
        egui::Align2::LEFT_TOP,
        truncate_label(&summary.name, max_chars),
        FontId::proportional(13.0),
        FG_PRIMARY,
    );

    let date_str = format_unix_date(summary.meta.modified_secs);
    let meta_str = if summary.meta.image_count > 0 {
        format!(
            "{date_str}  ·  {} strokes, {} img",
            summary.meta.stroke_count, summary.meta.image_count
        )
    } else {
        format!("{date_str}  ·  {} strokes", summary.meta.stroke_count)
    };
    painter.text(
        Pos2::new(card_rect.min.x + 2.0, thumb_rect.max.y + 26.0),
        egui::Align2::LEFT_TOP,
        meta_str,
        FontId::proportional(11.0),
        FG_DIM,
    );

    if resp.clicked() {
        action = Some(GalleryAction::OpenCanvas(summary.path.clone()));
        resp.surrender_focus();
    }

    resp.context_menu(|ui| {
        if ui.button("Open").clicked() {
            action = Some(GalleryAction::OpenCanvas(summary.path.clone()));
            ui.close();
        }
        if ui.button("Rename").clicked() {
            *modal_out = Some(GalleryModal::RenameCanvas {
                path: summary.path.clone(),
                input: summary.name.clone(),
            });
            ui.close();
        }
        if ui.button("Duplicate").clicked() {
            action = Some(GalleryAction::DuplicateCanvas(summary.path.clone()));
            ui.close();
        }
        if ui.button("Export PNG").clicked() {
            action = Some(GalleryAction::ExportCanvasPng(summary.path.clone()));
            ui.close();
        }
        if all_folders.len() > 1 {
            ui.menu_button("Move to Folder", |ui| {
                let current_parent = summary.path.parent();
                for f in all_folders {
                    if current_parent == Some(f.path.as_path()) {
                        continue;
                    }
                    if ui.button(&f.name).clicked() {
                        action = Some(GalleryAction::MoveCanvas(
                            summary.path.clone(),
                            f.path.clone(),
                        ));
                        ui.close();
                    }
                }
            });
        }
        ui.separator();
        if ui
            .button(RichText::new("Delete").color(DANGER_RED))
            .clicked()
        {
            *modal_out = Some(GalleryModal::DeleteCanvas {
                path: summary.path.clone(),
                name: summary.name.clone(),
            });
            ui.close();
        }
    });

    action
}

fn show_gallery_modal(
    ctx: &egui::Context,
    modal_slot: &mut Option<GalleryModal>,
) -> Option<GalleryAction> {
    let mut action = None;
    let mut close = false;

    let Some(modal) = modal_slot.as_mut() else {
        return None;
    };

    egui::Window::new(match modal {
        GalleryModal::NewFolder { .. } => "New Folder",
        GalleryModal::RenameFolder { .. } => "Rename Folder",
        GalleryModal::DeleteFolder { .. } => "Delete Folder",
        GalleryModal::RenameCanvas { .. } => "Rename Drawing",
        GalleryModal::DeleteCanvas { .. } => "Delete Drawing",
    })
    .collapsible(false)
    .resizable(false)
    .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
    .default_width(320.0)
    .show(ctx, |ui| {
        ui.add_space(4.0);
        match modal {
            GalleryModal::NewFolder { input } => {
                ui.label(RichText::new("Folder name:").color(FG_MUTED));
                let te = ui.add(
                    egui::TextEdit::singleline(input)
                        .hint_text("e.g. Gate CSE, nptel")
                        .desired_width(f32::INFINITY),
                );
                te.request_focus();
                ui.add_space(10.0);
                let submit = ui.input(|i| i.key_pressed(egui::Key::Enter)) && !input.trim().is_empty();
                ui.horizontal(|ui| {
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                    let ok = ui
                        .add_enabled(!input.trim().is_empty(), egui::Button::new("Create"))
                        .clicked();
                    if ok || submit {
                        action = Some(GalleryAction::CreateFolder(input.clone()));
                        close = true;
                    }
                });
            }
            GalleryModal::RenameFolder { path, input } => {
                ui.label(RichText::new("New folder name:").color(FG_MUTED));
                let te = ui.add(egui::TextEdit::singleline(input).desired_width(f32::INFINITY));
                te.request_focus();
                ui.add_space(10.0);
                let submit = ui.input(|i| i.key_pressed(egui::Key::Enter)) && !input.trim().is_empty();
                ui.horizontal(|ui| {
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                    let ok = ui
                        .add_enabled(!input.trim().is_empty(), egui::Button::new("Rename"))
                        .clicked();
                    if ok || submit {
                        action = Some(GalleryAction::RenameFolder(path.clone(), input.clone()));
                        close = true;
                    }
                });
            }
            GalleryModal::DeleteFolder { path, name, count } => {
                ui.label(
                    RichText::new(format!(
                        "Permanently delete folder \"{name}\" and its {count} drawing(s)?"
                    ))
                    .color(FG_PRIMARY),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                    if ui
                        .button(RichText::new("Delete").color(DANGER_RED))
                        .clicked()
                    {
                        action = Some(GalleryAction::DeleteFolder(path.clone()));
                        close = true;
                    }
                });
            }
            GalleryModal::RenameCanvas { path, input } => {
                ui.label(RichText::new("New drawing name:").color(FG_MUTED));
                let te = ui.add(egui::TextEdit::singleline(input).desired_width(f32::INFINITY));
                te.request_focus();
                ui.add_space(10.0);
                let submit = ui.input(|i| i.key_pressed(egui::Key::Enter)) && !input.trim().is_empty();
                ui.horizontal(|ui| {
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                    let ok = ui
                        .add_enabled(!input.trim().is_empty(), egui::Button::new("Rename"))
                        .clicked();
                    if ok || submit {
                        action = Some(GalleryAction::RenameCanvas(path.clone(), input.clone()));
                        close = true;
                    }
                });
            }
            GalleryModal::DeleteCanvas { path, name } => {
                ui.label(
                    RichText::new(format!("Permanently delete \"{name}.etch\"?"))
                        .color(FG_PRIMARY),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                    if ui
                        .button(RichText::new("Delete").color(DANGER_RED))
                        .clicked()
                    {
                        action = Some(GalleryAction::DeleteCanvas(path.clone()));
                        close = true;
                    }
                });
            }
        }
    });

    if close {
        *modal_slot = None;
    }
    action
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{}…", collected.trim_end())
    } else {
        collected
    }
}
