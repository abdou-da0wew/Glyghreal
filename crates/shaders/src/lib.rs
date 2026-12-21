#![no_std]
//! GPU shaders for Glyghreal, written in Rust and compiled to SPIR-V by
//! rust-gpu (see `crates/gpu/build.rs`).
//!
//! Buffer structs stick to `Vec4`/`Mat4` fields so the Rust `repr(C)` layout
//! matches the SPIR-V `std430` layout exactly.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, UVec2, Vec2, Vec3, Vec4, Vec4Swizzles};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// A sampled 2D image of floating-point channels.
pub type SampledImage2d = spirv_std::Image!(2D, type=f32, sampled);

/// World-space offset along the normal before a shadow lookup.
const NORMAL_BIAS: f32 = 0.02;
/// Depth bias against shadow acne.
const DEPTH_BIAS: f32 = 0.002;
/// Ambient fill so unlit faces stay readable.
const AMBIENT: f32 = 0.05;

/// A mesh vertex as uploaded by the engine.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GpuVertex {
    pub position: Vec4,
    pub normal: Vec4,
    pub color: Vec4,
}

/// One drawable object: transform plus surface parameters.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GpuInstance {
    pub model: Mat4,
    pub normal_matrix: Mat4,
    pub color: Vec4,
    /// x = roughness, y = metallic.
    pub surface: Vec4,
}

/// Per-frame matrices and view information shared by both passes.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Uniforms {
    pub camera_view_projection: Mat4,
    pub light_view_projection: Mat4,
    /// xyz = camera position.
    pub eye: Vec4,
    pub shadow_size: u32,
    pub light_count: u32,
    pub _pad: [u32; 2],
}

/// A light as uploaded by the engine.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GpuLight {
    /// Direction for directional lights, position for point lights.
    pub position: Vec4,
    /// rgb = color, w = intensity.
    pub color: Vec4,
    /// x = kind (0 directional, 1 point), y = range.
    pub params: Vec4,
}

/// Vertex stage of the main pass.
///
/// `vertex_index` is resolved by the hardware from the bound index buffer,
/// so it already includes the draw's base vertex.
#[spirv(vertex)]
#[allow(clippy::too_many_arguments)]
pub fn mesh_vs(
    #[spirv(vertex_index)] vertex_index: u32,
    #[spirv(instance_index)] instance_index: u32,
    #[spirv(descriptor_set = 0, binding = 0, storage_buffer)] vertices: &[GpuVertex],
    #[spirv(descriptor_set = 0, binding = 1, storage_buffer)] instances: &[GpuInstance],
    #[spirv(descriptor_set = 0, binding = 2, storage_buffer)] uniforms: &Uniforms,
    #[spirv(position)] clip_position: &mut Vec4,
    world_position: &mut Vec3,
    world_normal: &mut Vec3,
    color: &mut Vec3,
    surface: &mut Vec2,
) {
    let vertex = vertices[vertex_index as usize];
    let instance = instances[instance_index as usize];
    let world = instance.model * vertex.position;

    *clip_position = uniforms.camera_view_projection * world;
    *world_position = world.xyz();
    *world_normal = (instance.normal_matrix * vertex.normal).xyz();
    *color = vertex.color.xyz() * instance.color.xyz();
    *surface = Vec2::new(instance.surface.x, instance.surface.y);
}

/// Fragment stage of the main pass: Blinn-Phong with colored lights and a
/// directional shadow lookup.
#[spirv(fragment)]
#[allow(clippy::too_many_arguments)]
pub fn mesh_fs(
    world_position: Vec3,
    world_normal: Vec3,
    color: Vec3,
    surface: Vec2,
    #[spirv(descriptor_set = 0, binding = 2, storage_buffer)] uniforms: &Uniforms,
    #[spirv(descriptor_set = 0, binding = 3)] shadow_map: &SampledImage2d,
    #[spirv(descriptor_set = 0, binding = 4, storage_buffer)] lights: &[GpuLight],
    output: &mut Vec4,
) {
    let normal = normalize(world_normal);
    let view = normalize(uniforms.eye.xyz() - world_position);
    let albedo = srgb_to_linear(color);

    let roughness = surface.x.clamp(0.0, 1.0);
    let shininess = 2.0 + (1.0 - roughness) * 126.0;
    let specular_strength = 1.0 - roughness;

    let mut accumulated = Vec3::ZERO;
    for index in 0..uniforms.light_count {
        let light = lights[index as usize];
        let kind = light.params.x;
        let (to_light, attenuation) = if kind < 0.5 {
            (-normalize(light.position.xyz()), 1.0)
        } else {
            let delta = light.position.xyz() - world_position;
            let distance = delta.length();
            let fade = (1.0 - (distance / light.params.y.max(0.0001)).clamp(0.0, 1.0)).max(0.0);
            (delta / distance.max(0.0001), fade)
        };

        let n_dot_l = normal.dot(to_light).max(0.0);
        if n_dot_l <= 0.0 || attenuation <= 0.0 {
            continue;
        }
        let half = normalize(to_light + view);
        let specular = normal.dot(half).max(0.0).powf(shininess) * specular_strength;
        let visibility = if kind < 0.5 {
            shadow_visibility(world_position, normal, uniforms, shadow_map)
        } else {
            1.0
        };

        let energy = light.color.w * attenuation * visibility;
        accumulated += (albedo * n_dot_l + Vec3::splat(specular)) * light.color.xyz() * energy;
    }

    let linear = (Vec3::splat(AMBIENT) * albedo + accumulated).clamp(Vec3::ZERO, Vec3::ONE);
    *output = linear_to_srgb(linear).extend(1.0);
}

/// Vertex stage of the shadow pass: projects into the light's clip space and
/// forwards the normalized depth.
#[spirv(vertex)]
pub fn shadow_vs(
    #[spirv(vertex_index)] vertex_index: u32,
    #[spirv(instance_index)] instance_index: u32,
    #[spirv(descriptor_set = 0, binding = 0, storage_buffer)] vertices: &[GpuVertex],
    #[spirv(descriptor_set = 0, binding = 1, storage_buffer)] instances: &[GpuInstance],
    #[spirv(descriptor_set = 0, binding = 2, storage_buffer)] uniforms: &Uniforms,
    #[spirv(position)] clip_position: &mut Vec4,
    depth: &mut f32,
) {
    let vertex = vertices[vertex_index as usize];
    let world = instances[instance_index as usize].model * vertex.position;
    let clip = uniforms.light_view_projection * world;
    *clip_position = clip;
    // z/w is linear in screen space, so interpolating it is exact.
    *depth = clip.z / clip.w;
}

/// Fragment stage of the shadow pass: stores the depth in a color target so
/// the main pass can fetch it without a depth sampler.
#[spirv(fragment)]
pub fn shadow_fs(depth: f32, output: &mut f32) {
    *output = depth;
}

/// 1 when the point is lit, 0 when it is shadowed.
fn shadow_visibility(
    position: Vec3,
    normal: Vec3,
    uniforms: &Uniforms,
    shadow_map: &SampledImage2d,
) -> f32 {
    let clip = uniforms.light_view_projection * (position + normal * NORMAL_BIAS).extend(1.0);
    if clip.w <= 0.0 {
        return 1.0;
    }
    let ndc = clip.xyz() / clip.w;
    if ndc.x < 0.0 || ndc.x > 1.0 || ndc.y < 0.0 || ndc.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0 {
        return 1.0;
    }

    let size = uniforms.shadow_size.max(1);
    let x = ((ndc.x * size as f32) as u32).min(size - 1);
    // Terminal-style Y flip matches the shadow pass rasterization.
    let y = (((1.0 - ndc.y) * size as f32) as u32).min(size - 1);
    let stored = shadow_map.fetch(UVec2::new(x, y)).x;

    if ndc.z - DEPTH_BIAS <= stored {
        1.0
    } else {
        0.0
    }
}

/// Normalizes a vector without glam's finite-value guard.
///
/// glam's `normalize` checks `is_finite`, which compiles to a comparison
/// against `f32::INFINITY`, and naga rejects the infinite constant. Returns
/// zero for a zero-length vector.
fn normalize(vector: Vec3) -> Vec3 {
    let length_squared = vector.dot(vector);
    if length_squared > 0.0 {
        vector * (1.0 / length_squared.sqrt())
    } else {
        Vec3::ZERO
    }
}

/// Converts an sRGB color to linear light.
fn srgb_to_linear(color: Vec3) -> Vec3 {
    Vec3::new(decode(color.x), decode(color.y), decode(color.z))
}

fn decode(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts linear light back to sRGB.
fn linear_to_srgb(color: Vec3) -> Vec3 {
    Vec3::new(encode(color.x), encode(color.y), encode(color.z))
}

fn encode(value: f32) -> f32 {
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}
