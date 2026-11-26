<div align="center">
  <img src="assets/etch_icon.png" alt="Etch Icon" width="96" height="96" />
  <h1>Etch</h1>
  <p><strong>A blazing-fast, native Rust infinite-canvas study &amp; mindmapping app for Windows.</strong></p>
  <p>
    Built with <code>winit</code> + <code>wgpu</code> + <code>egui</code> + <code>rstar</code> + Win32 Raw HID / <code>WM_POINTER</code>.<br/>
    Zero cloud accounts. Zero subscriptions. Zero lag at 100,000+ strokes.
  </p>
</div>

<p align="center">
  <img src="assets/screenshots/canvas_mindmap.png" alt="Etch infinite canvas with borderless top bar, compact dock, quick shapes, highlighter, pasted screenshots, and transform box" width="100%" />
</p>

---

## Why Etch?

**Etch** is designed for large, non-linear technical mindmaps (e.g., GATE CSE, systems, math, and lecture notes) on **Windows + screenless pen tablets (Huion)**, pairing tactile infinite-canvas speed with a distraction-free dark workspace:

- **>95% unobstructed canvas** with a borderless top bar, inline canvas rename, collapsible Ahmni-style dock, and `F11` fullscreen.
- **Simultaneous left-hand touchpad + right-hand pen tablet**: native Windows Raw Input HID Precision Touchpad (`WM_INPUT`) lets you smoothly pan in 2D and pinch-zoom with your left hand **while your Huion stylus is hovering**.
- **100% local-first**: fast compressed `.etch` binary files organized in real folders on disk, with crash-safe background auto-save, rolling `.bak` backups, and automatic corruption recovery.

---

## Showcase

### Folder & Visual Thumbnail Gallery
Organize canvases into real local folders with live thumbnails, search filtering, sorting, folder CRUD, and one-click `+ New Drawing`. Each `.etch` file remembers its exact camera position, zoom level, background, and grid state.

<p align="center">
  <img src="assets/screenshots/gallery.png" alt="Etch local folder and visual thumbnail gallery" width="100%" />
</p>

### Speed UI, OKLCH Color Wheel & Customizable Palette
Zero nested menus. Switch tools, 6 fine-grained pen widths (`1 / 1.5 / 2 / 2.5 / 3 / 4`), and a persistent customizable 16-slot palette (click again or right-click any swatch to edit), or pop open the perceptual **OKLCH Copic-inspired color wheel** (`C`) and **Concepts-style radial wheel** (`Q` / `W`).

<p align="center">
  <img src="assets/screenshots/canvas_radial_color.png" alt="Etch perceptual OKLCH Copic-inspired color wheel and compact dock" width="100%" />
</p>

### Loop-First Multi-Lasso & Unified Transform Box
Freeform and Box lasso (`L` / `S`) with **Partial** and **Full** containment modes grab handwritten strokes and pasted screenshots together. Move, uniformly resize, stretch X/Y, rotate, flip, recolor, duplicate (`Ctrl+D`), delete, or export just the selection to PNG.

<p align="center">
  <img src="assets/screenshots/canvas_lasso.png" alt="Etch multi-lasso selection and transform box over strokes and highlighters" width="100%" />
</p>

### Built for Scale — 100K+ Strokes & Live Telemetry (`F3`)
Backed by `rstar` R-tree spatial indexing, GPU vertex-shader capsule frustum culling, zero-copy `Arc<[StrokePoint]>` snapshots, lazy mipmapped image uploads, and a 256 MB LRU VRAM cache.

<p align="center">
  <img src="assets/screenshots/stress_telemetry.png" alt="Etch 50,000 strokes and 20 embedded images at 25% zoom running at 120 FPS with F3 telemetry HUD" width="100%" />
</p>

> **Release Benchmark (100,000 strokes + 50 unique 800×500 images, RTX 4050 Vulkan):**
>
> | Workload | Metric |
> |---|---|
> | **100% zoom pan/draw** | **0.32 ms** avg (`0.43 ms` p95) |
> | **15% zoom** (57,097 strokes & 24 images visible) | **7.04 ms** avg (`9.38 ms` p95) |
> | **`.etch` v2 save** (37.78 MB, parallel PNG + zlib) | **382.9 ms** warm / **454.4 ms** cold |
> | **`.etch` v2 load** | **314.6 ms** |
> | **Process RSS** | **~467 MB** |

---

## Key Features

### Ink, Highlighter & Rendering
- **Analytic SDF Vector Ink**: razor-sharp anti-aliased strokes across `15%–500%` zoom, with crisp sub-pixel rendering when zoomed out (no joint blobbing).
- **Natural Ink (`N`)**: optional tapered SDF capsules with subtle velocity taper and clamped Huion stylus pressure hint, or uniform monoline ink by default.
- **MAX-Blended Highlighter**: thick semi-transparent highlighter rendered cleanly behind ink so text and formulas never wash out.
- **3 Canvas Backgrounds & GPU Dot Grid (`G`)**: pitch-black, slate, and light paper themes with an `f64`-offset multi-scale dot grid.
- **Manual FPS Limit**: match display refresh rate or cap canvas FPS directly from the top bar.

### Hardware & Navigation
- **`f64` World Camera**: zero floating-point jitter at extreme zoom levels.
- **Dual-Mode `Space` Panning**: hold `Space` + glide hovering pen for 1:1 hover-pan (ideal when mapped to a Huion barrel button), or quick-tap `Space` to toggle Pan mode.
- **Raw HID Precision Touchpad**: zero-rail diagonal 2-finger pan, cursor-anchored continuous pinch-zoom, and smooth inertia that works simultaneously with pen hover (`IDirectManipulationViewport` + mouse wheel fallbacks included).
- **Hover Cursor Reticle**: live size/color preview before the stylus touches down on a screenless tablet.

### Tools, Shapes & Screenshots
- **Pasted Screenshots (`Ctrl+V` / Drag & Drop)**: crisp zoomed in, mipmapped when zoomed out, and selectable/transformable alongside strokes.
- **Quick Shapes (`R`)**: `Line`, `Arrow`, `Box`, `Diamond`, and `Circle` primitives, plus `Shift` straight-line snapping — all emitted as standard editable strokes.
- **Stroke & Slice Erasers (`E`)**: delete entire strokes or geometrically slice/split segments cleanly.
- **High-Res PNG Export (`Ctrl+Shift+E`)**: HUD-free GPU export of the full canvas or current selection.

### Local-First Persistence & Crash Safety
- **`.etch` v2 Binary Format**: fast-read header + embedded PNG thumbnail + deduplicated images + parallel PNG encode/decode + buffered zlib compression.
- **Atomic Auto-Save Worker**: debounced background writes using temp files, `sync_all`, 5× Windows rename retry, rolling `.bak` backups, and automatic corruption recovery — never blocks the input or render thread.

---

## Keyboard & Tablet Shortcuts

| Shortcut | Action |
|---|---|
| `P` / `M` / `R` | Pen / Highlighter / Quick Shapes |
| `N` | Toggle Natural Ink (tapered pressure/velocity) |
| `E` | Eraser (tap to lock, hold-and-release to snap back) |
| `L` / `S` | Multi-Lasso (tap to lock, hold-and-release to snap back) |
| `X` | Context mode toggle (Eraser `Stroke ↔ Slice`, Lasso `Free ↔ Box`, Shape cycle) |
| `1`–`8` | Instant pen/highlighter presets |
| `Space` (hold) / Right-drag / Middle-drag | Spring-loaded 1:1 Hover-Pan / Pan |
| `Space` (tap) / `H` | Toggle Pan mode |
| `Z`+Drag / `Alt`+Drag / `+` / `-` | Cursor-anchored zoom (`15%–500%`) |
| `F` / `0` | Zoom-to-fit whole canvas / Reset to 100% at origin |
| `Q` / `W` | Cursor-popped Radial Wheel / Toggle pinned Radial Wheel |
| `C` / `Tab` | Toggle OKLCH Color Wheel / Collapse or expand dock |
| `G` / `F11` / `F3` | Toggle dot grid / Fullscreen / Dev Telemetry HUD |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Ctrl+V` / `Ctrl+D` | Paste screenshot at cursor / Duplicate selection |
| `Ctrl+S` / `Ctrl+Shift+E` | Manual save / Export high-res PNG |

---

## Building & Running

### Prerequisites
- **Windows 10/11** (DX12 / Vulkan GPU)
- **Rust toolchain** (edition 2024, `rustc 1.99+`)

### Build & Run
```bash
# Release build (optimized with LTO, embeds assets/etch.ico, hides console window)
cargo build --release
.\target\release\etch.exe

# Run unit tests
cargo test
```

### Useful CLI Flags
```bash
# Launch directly into the Folder Gallery (or a populated demo gallery)
.\target\release\etch.exe --gallery
.\target\release\etch.exe --demo-gallery --gallery

# Launch with built-in demo scenes
.\target\release\etch.exe --demo-m3 --fit
.\target\release\etch.exe --demo-m2 --fit --color-picker

# Run the GPU stress test with live F3 telemetry HUD
.\target\release\etch.exe --stress 50000 --stress-images 20 --telemetry --zoom 25

# Export a .etch file directly to PNG
.\target\release\etch.exe --open path\to\canvas.etch --export-png out.png
```

---

## Architecture

| Layer | Crate / API | Role |
|---|---|---|
| Windowing & Loop | `winit` (`ControlFlow::Wait`) | Event-driven native Win32 window (0% idle CPU/GPU) |
| GPU Rendering | `wgpu` (DX12 / Vulkan) | Analytic SDF strokes, MAX-blended highlighter, mipmapped images, GPU dot grid |
| Spatial Index | `rstar` | $O(\log N)$ viewport culling, lasso hit-testing, stroke/slice erasing |
| UI Overlay | `egui` + `egui-wgpu` | Compact dock, Folder Gallery, OKLCH color wheel, radial wheel, `F3` HUD |
| Tablet & Touchpad | `windows` / `windows-sys` | Win32 `WM_POINTER` stylus + Raw Input HID Precision Touchpad + DirectManipulation |
| Persistence | `flate2` + `png` + `image` + `arboard` | `.etch` v2 binary format, atomic background auto-save, clipboard & PNG export |

For deep architectural notes and milestone history, see [DESIGN.md](DESIGN.md) and [ROADMAP.md](ROADMAP.md).
