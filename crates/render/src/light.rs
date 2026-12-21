//! Lights, materials and the shading model.
//!
//! This is the CPU reference shading path. The GPU lighting pass (M4) mirrors
//! it, so the math is kept simple and portable to a shader: Blinn-Phong with
//! colored lights, plus ambient so unlit faces stay readable.

use glyghreal_terminal::Rgb;

use crate::math::Vec3;

/// Ambient light so faces turned away from every light stay readable.
const AMBIENT: f32 = 0.05;
/// Blinn-Phong exponent for fully rough surfaces.
const MIN_SHININESS: f32 = 2.0;
/// Extra exponent at the mirror end of the roughness range.
const SHININESS_RANGE: f32 = 126.0;

/// Shape of a light source.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum LightKind {
    /// Infinitely distant light such as the sun. `direction` points from the
    /// light toward the scene.
    Directional { direction: Vec3 },
    /// Omnidirectional light at a position; `range` is where it fades out.
    Point { position: Vec3, range: f32 },
}

/// A colored light.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Light {
    pub kind: LightKind,
    pub color: Rgb,
    /// Linear intensity multiplier.
    pub intensity: f32,
}

impl Light {
    /// A distant colored light.
    pub fn directional(direction: Vec3, color: Rgb, intensity: f32) -> Self {
        Self {
            kind: LightKind::Directional { direction },
            color,
            intensity,
        }
    }

    /// A colored point light with a finite range.
    pub fn point(position: Vec3, range: f32, color: Rgb, intensity: f32) -> Self {
        Self {
            kind: LightKind::Point { position, range },
            color,
            intensity,
        }
    }
}

/// Surface response used by lighting and, later, by reflections.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Material {
    pub albedo: Rgb,
    /// 0 = mirror smooth, 1 = fully diffuse.
    pub roughness: f32,
    /// 0 = dielectric, 1 = metal.
    pub metallic: f32,
}

impl Material {
    /// A matte white surface.
    pub const DEFAULT: Self = Self {
        albedo: Rgb::WHITE,
        roughness: 0.8,
        metallic: 0.0,
    };
}

/// Shades one surface point with every light.
///
/// `position` is the world-space point, `normal` the unit surface normal and
/// `view` the unit direction from the surface toward the eye. Returns linear
/// RGB in `0..=1`, ready for accumulation and tone mapping.
pub fn shade(
    position: Vec3,
    normal: Vec3,
    view: Vec3,
    material: Material,
    lights: &[Light],
) -> [f32; 3] {
    shade_with_visibility(position, normal, view, material, lights, |_| 1.0)
}

/// Shades one surface point with a per-light visibility factor.
///
/// `visibility` returns 1 for a fully lit light, 0 for a fully shadowed one
/// and anything between for soft transitions.
pub fn shade_with_visibility(
    position: Vec3,
    normal: Vec3,
    view: Vec3,
    material: Material,
    lights: &[Light],
    mut visibility: impl FnMut(&Light) -> f32,
) -> [f32; 3] {
    let albedo = [
        srgb_to_linear(material.albedo.r as f32 / 255.0),
        srgb_to_linear(material.albedo.g as f32 / 255.0),
        srgb_to_linear(material.albedo.b as f32 / 255.0),
    ];
    let roughness = material.roughness.clamp(0.0, 1.0);
    let shininess = MIN_SHININESS + (1.0 - roughness) * SHININESS_RANGE;
    let specular_strength = 1.0 - roughness;
    let mut result = [0.0f32; 3];

    for light in lights {
        let (to_light, attenuation) = match light.kind {
            LightKind::Directional { direction } => (-direction.normalize_or_zero(), 1.0),
            LightKind::Point {
                position: light_position,
                range,
            } => {
                let delta = light_position - position;
                let distance = delta.length();
                let to_light = delta / distance.max(f32::EPSILON);
                let fade = (1.0 - (distance / range.max(f32::EPSILON)).clamp(0.0, 1.0)).max(0.0);
                (to_light, fade)
            }
        };

        let n_dot_l = normal.dot(to_light).max(0.0);
        if n_dot_l <= 0.0 || attenuation <= 0.0 {
            continue;
        }
        let half = (to_light + view).normalize_or_zero();
        let specular = normal.dot(half).max(0.0).powf(shininess) * specular_strength;

        let color = [
            light.color.r as f32 / 255.0,
            light.color.g as f32 / 255.0,
            light.color.b as f32 / 255.0,
        ];
        let energy = light.intensity * attenuation * visibility(light).clamp(0.0, 1.0);
        for channel in 0..3 {
            result[channel] += (albedo[channel] * n_dot_l + specular) * color[channel] * energy;
        }
    }

    for (channel, value) in result.iter_mut().enumerate() {
        *value = (AMBIENT * albedo[channel] + *value).clamp(0.0, 1.0);
    }
    result
}

/// Converts an sRGB component to linear light.
pub fn srgb_to_linear(component: f32) -> f32 {
    if component <= 0.04045 {
        component / 12.92
    } else {
        ((component + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a linear component back to sRGB.
pub fn linear_to_srgb(component: f32) -> f32 {
    if component <= 0.003_130_8 {
        component * 12.92
    } else {
        1.055 * component.powf(1.0 / 2.4) - 0.055
    }
}

/// Encodes linear RGB into a terminal color.
pub fn linear_to_rgb(color: [f32; 3]) -> Rgb {
    let channel = |value: f32| (linear_to_srgb(value.clamp(0.0, 1.0)) * 255.0 + 0.5) as u8;
    Rgb::new(channel(color[0]), channel(color[1]), channel(color[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn white_matte() -> Material {
        Material {
            albedo: Rgb::WHITE,
            roughness: 1.0,
            metallic: 0.0,
        }
    }

    #[test]
    fn srgb_round_trips() {
        for value in [0.0, 0.02, 0.5, 1.0] {
            let back = linear_to_srgb(srgb_to_linear(value));
            assert!((back - value).abs() < 1e-5, "{value} -> {back}");
        }
    }

    #[test]
    fn lit_face_is_brighter_than_dark_side() {
        let light = Light::directional(-Vec3::Z, Rgb::WHITE, 1.0);
        let lit = shade(Vec3::ZERO, Vec3::Z, Vec3::Z, white_matte(), &[light]);
        let unlit = shade(Vec3::ZERO, -Vec3::Z, Vec3::Z, white_matte(), &[light]);
        assert!(lit[0] > unlit[0]);
    }

    #[test]
    fn light_color_tints_the_result() {
        let light = Light::directional(-Vec3::Z, Rgb::RED, 1.0);
        let shaded = shade(Vec3::ZERO, Vec3::Z, Vec3::Z, white_matte(), &[light]);
        assert!(shaded[0] > shaded[1] && shaded[0] > shaded[2]);
    }

    #[test]
    fn point_light_fades_with_distance() {
        let near = Light::point(Vec3::new(0.0, 0.0, 1.0), 10.0, Rgb::WHITE, 1.0);
        let far = Light::point(Vec3::new(0.0, 0.0, 9.0), 10.0, Rgb::WHITE, 1.0);
        let near_light = shade(Vec3::ZERO, Vec3::Z, Vec3::Z, white_matte(), &[near]);
        let far_light = shade(Vec3::ZERO, Vec3::Z, Vec3::Z, white_matte(), &[far]);
        assert!(near_light[0] > far_light[0]);
    }

    #[test]
    fn no_lights_leaves_only_ambient() {
        let shaded = shade(Vec3::ZERO, Vec3::Z, Vec3::Z, white_matte(), &[]);
        assert!(
            shaded
                .iter()
                .all(|channel| *channel > 0.0 && *channel < 0.1)
        );
    }

    #[test]
    fn smooth_surfaces_get_a_stronger_highlight() {
        let light = Light::directional(-Vec3::Z, Rgb::WHITE, 1.0);
        let black = |roughness| Material {
            albedo: Rgb::BLACK,
            roughness,
            metallic: 0.0,
        };
        let smooth = shade(Vec3::ZERO, Vec3::Z, Vec3::Z, black(0.1), &[light]);
        let rough = shade(Vec3::ZERO, Vec3::Z, Vec3::Z, black(1.0), &[light]);
        assert!(smooth[0] > rough[0]);
    }

    #[test]
    fn visibility_scales_a_light() {
        let light = Light::directional(-Vec3::Z, Rgb::WHITE, 1.0);
        let lit = shade_with_visibility(
            Vec3::ZERO,
            Vec3::Z,
            Vec3::Z,
            white_matte(),
            &[light],
            |_| 1.0,
        );
        let shadowed = shade_with_visibility(
            Vec3::ZERO,
            Vec3::Z,
            Vec3::Z,
            white_matte(),
            &[light],
            |_| 0.0,
        );
        assert!(lit[0] > shadowed[0]);
    }

    #[test]
    fn linear_to_rgb_ends() {
        assert_eq!(linear_to_rgb([0.0, 0.0, 0.0]), Rgb::BLACK);
        assert_eq!(linear_to_rgb([1.0, 1.0, 1.0]), Rgb::WHITE);
    }
}
