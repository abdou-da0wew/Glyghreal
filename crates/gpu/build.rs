//! Builds the Rust shader crate with rust-gpu and exposes the artifact path.//!
//! `cargo-gpu-install` resolves the rust-gpu version from the shader crate's
//! `spirv-std` dependency and keeps the pinned nightly toolchain isolated in
//! `~/.cache/rust-gpu`, so the rest of the workspace stays on stable Rust.
//! The first build downloads that toolchain and compiles the SPIR-V backend.

use std::path::PathBuf;

use cargo_gpu_install::install::Install;
use cargo_gpu_install::spirv_builder::{ShaderPanicStrategy, SpirvMetadata};

fn main() -> anyhow::Result<()> {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let crate_path = [manifest_dir, "..", "shaders"]
        .iter()
        .copied()
        .collect::<PathBuf>();

    // wgpu consumes SPIR-V natively on Vulkan. This target keeps rust-gpu
    // from running the WGSL conversion (and its strict naga validation) at
    // build time.
    let target = "spirv-unknown-vulkan1.1";
    let install = Install::from_shader_crate(crate_path.clone())
        .within_build_script()
        .run()?;
    let mut builder = install.to_spirv_builder(crate_path, target);
    builder.build_script.defaults = true;
    builder.release = true;
    builder.shader_panic_strategy = ShaderPanicStrategy::SilentExit;
    builder.spirv_metadata = SpirvMetadata::Full;

    let compile_result = builder.build()?;
    let artifact = compile_result.module.unwrap_single();

    println!("cargo::rustc-env=SHADER_SPV_PATH={}", artifact.display());
    Ok(())
}
