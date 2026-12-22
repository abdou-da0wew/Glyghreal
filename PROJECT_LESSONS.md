# Glyghreal project lessons

Non-obvious things learned while building this project.

- 2026-12-21: rust-gpu pins its own nightly toolchain. Never switch the system
  toolchain for it; `cargo-gpu-install` isolates it under `~/.cache/rust-gpu`,
  so the engine stays on stable Rust.
- 2026-12-21: wgpu consumes WGSL. The shader build targets
  `spirv-unknown-naga-wgsl` so rust-gpu emits SPIR-V and naga translates it to
  WGSL at build time; the host crate includes the artifact with
  `include_str!(env!("SHADER_WGSL_PATH"))`.
- 2026-12-21: The shader crate must be `no_std` and use `glam` with
  `default-features = false`; enabling std breaks the GPU build.
- 2026-12-21: Terminal frames can be hundreds of KB of escape sequences. Build
  the whole frame in one buffer and write it once; never queue per cell.
- 2026-12-21: Autowrap makes the cursor position after the last column
  ambiguous across terminals, so the renderer forgets the cursor position at
  the end of a row instead of assuming it wrapped.
- 2026-12-21: The GPU crates' dependencies may not be in the local cargo cache,
  and workspace resolution covers every member. To test the terminal crates
  offline, copy them into a scratch workspace without the GPU members rather
  than editing the real workspace.
- 2026-12-21: wgpu 31 removed the `parking_lot` feature that the wgpu 30
  rust-gpu template still lists; cargo fails resolution with "wgpu does not
  have that feature". Check the live feature list (`cargo info wgpu`) before
  copying a template's feature set.
- 2026-12-21: glam 0.34 made every type family a cargo feature (`u32`, `i32`,
  `f64`, ...) and moved the camera helpers from `Mat4` into `glam::camera`
  (`rh::view::look_at_mat4`, `rh::proj::directx::perspective`). With
  `default-features = false`, integer types like `UVec2`/`UVec3` do not exist
  until the `u32` (or `integer-types`) feature is enabled, and each crate must
  opt in. Use the DirectX projection (Z 0..1, Y up) for the terminal
  rasterizer, which flips Y itself.
- 2026-12-21: Rust builds for this project run on a Colab VM through the
  `colab` CLI, not on the laptop. Sync source through the GitHub repo
  (`git clone`/`git pull` on the VM); the VM keeps its filesystem and kernel
  state between `colab exec` calls, so the Rust toolchain survives.
- 2026-12-21: `colab exec` gives up after 30s of silence from the kernel
  ("Timeout waiting for output"), even though the work continues on the VM.
  Start long builds with `nohup ... > build.log 2>&1 &` and tail the log
  instead of waiting inside one cell.
- 2026-12-21: The shadow map sampled its depth buffer with a different
  NDC-to-screen mapping than the rasterizer wrote it with (`1 - y` instead of
  `0.5 - y * 0.5`, and no half-offset on x), so every lookup read the wrong
  pixel and all points looked lit. Any screen-space lookup must mirror the
  rasterizer's coordinate transform exactly. An instrumented assertion that
  prints the NDC, pixel and stored depth pinpoints a sampling mismatch in one
  run.
- 2026-12-21: A demo capture through `script` inside a Colab bash cell showed a
  non-default dither mode, because the pty forwarded the cell's remaining
  script text as keystrokes (the `d` in a binary path toggled it). Redirect
  stdin from `/dev/null` for smoke runs that need no input, and compare the
  overlay against the code's defaults before chasing a phantom bug. Pin
  settings with CLI flags when captures must be reproducible.
- 2026-12-21: The CPU rasterizer dropped any triangle with a vertex behind the
  camera, so a ground plane with one corner behind the viewer vanished while
  the GPU drew it fully. Clip in clip space against `w > epsilon` and fan the
  resulting polygon. Detection: render the same deterministic frame on both
  paths; a large region present on one and missing on the other points at
  clipping, not shading.
- 2026-12-21: Wall-clock animation made frame captures incomparable between
  runs. A fixed timestep per frame makes `--frames N` deterministic across
  machines and render paths.
- 2026-12-21: Naga rejects infinite float constants, and `f32::INFINITY`
  (`1.0 / 0.0`) sneaks into every shader module through `is_finite` checks. In
  glam 0.34, `normalize` and `normalize_or_zero` call `is_finite`, so shader
  code must use a local normalize helper; otherwise the SPIR-V module is
  rejected at runtime with "Float literal is infinite". Inspect the final
  SPIR-V (`--dump-post-link`) and its call graph to find the user, since the
  error only names a naga arena index.
- 2026-12-21: wgpu 31 API details: `TextureDescriptor` requires
  `texture_binding_view_dimension`, `DepthStencilState` fields are `Option`s,
  `push_error_scope` returns a guard whose `pop()` is a future, and
  `draw_indexed` requires an actual bound index buffer (the hardware resolves
  indices before the vertex shader), so shaders index vertex storage directly.
- 2026-12-21: A synchronous GPU readback dominated the frame: 8.01 ms waiting
  against 0.02 ms decoding, because every frame waited for its own submission.
  Double-buffer the readback and decode the previous frame before submitting
  the next one; also cache static buffers keyed by their settings. Scene time
  on the GPU path dropped from 9.31 ms to 0.94 ms. Detection: `--stats` stage
  timings first, then finer timings inside the suspicious stage before
  optimizing anything.
- 2026-12-21: A render target sampled by a later pass needs `TEXTURE_BINDING`
  usage at creation time; wgpu only reports it when the bind group is created
  ("Usage flags ... do not contain required usage flags").
- 2026-12-21: A silently failed file download left a stale binary in place and
  made a correct fix look broken. Check the download message or file mtime
  before interpreting the program's output.
