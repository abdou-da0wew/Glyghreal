#![no_std]
//! GPU shaders for glyghreal, written in Rust and compiled to SPIR-V by
//! rust-gpu (see `crates/gpu/build.rs`).

use glam::UVec3;
use spirv_std::spirv;

/// M0 smoke shader: writes `input[i] * input[i]` into `output[i]`.
///
/// Dispatched with one invocation per element; the bounds check guards the
/// tail of the last workgroup.
#[spirv(compute(threads(64)))]
pub fn square(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(descriptor_set = 0, binding = 0, storage_buffer)] input: &[u32],
    #[spirv(descriptor_set = 0, binding = 1, storage_buffer)] output: &mut [u32],
) {
    let index = id.x as usize;
    if index < input.len() {
        output[index] = input[index].wrapping_mul(input[index]);
    }
}
