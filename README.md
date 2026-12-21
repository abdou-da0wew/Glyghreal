# Glyghreal

**A 3D game engine for the terminal.** Real-time 3D scenes, colored lighting,
shadows, physics and GPU compute, rendered as ASCII/Unicode cell art and
written straight to your terminal. Shaders are written in Rust.

![language: Rust](https://img.shields.io/badge/language-Rust-orange)
![GPU: Vulkan via wgpu](https://img.shields.io/badge/GPU-Vulkan%20via%20wgpu-blue)
![license: MIT](https://img.shields.io/badge/license-MIT-green)

## Status

Milestone 1 of 7 is done. The terminal backend, software rasterizer, camera,
indexed meshes and the ASCII mapping stage work, and the demo renders a
spinning cube at a 60 FPS target in a 120x40 terminal. Lighting and shadows
come next.

## Architecture

| Crate | Role |
|---|---|
| `crates/core` | Frame timing and shared foundations |
| `crates/terminal` | Cell buffers, diffed ANSI renderer, raw-mode screen, display metrics (CPI, color depth) |
| `crates/render` | Software rasterizer, camera, meshes, lights and materials, ASCII mapping |
| `crates/shaders` | GPU shaders written in Rust (`no_std`, compiled by rust-gpu) |
| `crates/gpu` | wgpu device management and compute dispatch |
| `crates/demo` | Runnable demo application |

A frame moves through the pipeline like this:

```text
scene -> model/view/projection -> triangle rasterization (z-buffer)
      -> shaded color buffer -> per-cell block average
      -> glyph + color -> diffed ANSI -> terminal
```

The GPU path (M4 onward) keeps the same final stages but moves rasterization,
lighting and glyph selection into compute passes, reading back only the small
cell grid.

## Roadmap

- [x] M0: workspace, terminal backend, rust-gpu toolchain smoke test
- [x] M1: CPU rasterizer, camera, ASCII ramp and color, spinning cube
- [ ] M2: scene + OBJ loading, materials, colored multi-light Blinn-Phong,
      directional shadow map on the CPU
- [ ] M3: ASCII quality: glyph coverage matching, edge-aware glyphs, dithering
      (Bayer, blue noise, error diffusion), color-depth quantization
- [ ] M4: GPU path: wgpu render target, G-buffer, compute lighting pass, GPU
      shadow map, ASCII/dither compute, async readback; verified against the
      CPU reference
- [ ] M5: rapier3d physics and collider debug view
- [ ] M6: full pipeline in Rust shaders (rust-gpu), screen-space reflections
      and rough reflections, per-terminal metrics tuning
- [ ] M7: demo, benchmarks, docs

### Feature placement

Where each requested feature lands, so nothing gets rushed:

| Feature | Milestone |
|---|---|
| Cell/char spacing, CPI, color depth (`CellMetrics`) | M1 foundation, used from M2 on, tuned in M6 |
| Colored lights, multi-light shading | M2 (CPU), M4 (GPU pass) |
| Shadows | M2 (CPU shadow map), M4 (GPU shadow map) |
| Materials (roughness/metallic, reflection-ready) | M2 |
| Reflections (screen-space, not raytracing) | M6 on the GPU path |
| Physics | M5 |

## Requirements

- Rust stable. rust-gpu's pinned nightly is managed separately by
  `cargo-gpu-install` and cached in `~/.cache/rust-gpu`.
- Vulkan drivers. NVIDIA, AMD and Intel GPUs all work through wgpu's Vulkan
  backend.
- A truecolor terminal.

## Run

```bash
# interactive demo, q / Esc / Ctrl+C to quit
cargo run -p glyghreal-demo

# fixed number of frames (smoke test)
cargo run -p glyghreal-demo -- --frames 120

# GPU compute smoke test: squares numbers with the Rust shader
cargo run -p glyghreal-gpu --example smoke
```

## Test

```bash
cargo test -p glyghreal-core -p glyghreal-terminal -p glyghreal-render
```

## Design notes

- The terminal renderer diffs cells against the previous frame and
  deduplicates color sequences, then writes one buffered blob per frame.
- Projection uses the DirectX NDC convention (Z in `0..1`, Y up) because the
  rasterizer keeps depth in `0..1` and flips Y only when mapping to terminal
  rows, which grow downward.
- Cell metrics (cell size, DPI, color depth) drive camera aspect correction
  and supersampling instead of hardcoding an 8x16 cell.
- Shaders are Rust (`no_std`), compiled to SPIR-V by rust-gpu; the
  `spirv-unknown-naga-wgsl` target translates that to WGSL at build time so
  wgpu consumes it natively.
- One Vulkan code path covers NVIDIA and AMD GPUs on Linux.

## License

MIT. See [LICENSE](LICENSE).
