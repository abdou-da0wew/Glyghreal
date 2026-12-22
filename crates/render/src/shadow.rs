//! Directional shadow map.

use glyghreal_terminal::Rgb;

use crate::math::{Mat4, Vec3, camera};
use crate::raster::Framebuffer;
use crate::scene::Object;

/// Constant depth bias against shadow acne.
///
/// The shadow depth range spans tens of world units, so the bias must cover
/// roughly one shadow texel of depth error, not a fixed epsilon.
const DEPTH_BIAS: f32 = 0.006;
/// World-space offset along the normal before the depth lookup.
const NORMAL_BIAS: f32 = 0.05;

/// Depth buffer rendered from a directional light.
///
/// A point is in shadow when it sits behind the depth stored for its pixel.
/// The map is an orthographic box around the scene, so its resolution does
/// not depend on distance from the light.
pub struct ShadowMap {
    depth: Framebuffer,
    light_view_projection: Mat4,
}

impl ShadowMap {
    /// Creates a map covering `radius` around `center` for a light shining
    /// along `light_direction` (from the light into the scene).
    pub fn new(size: usize, center: Vec3, radius: f32, light_direction: Vec3) -> Self {
        let direction = light_direction.normalize_or_zero();
        let eye = center - direction * radius * 2.0;
        // Any up vector works except one parallel to the light.
        let up = if direction.dot(Vec3::Y).abs() > 0.99 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let view = camera::rh::view::look_at_mat4(eye, center, up);
        let projection = camera::rh::proj::directx::orthographic(
            -radius,
            radius,
            -radius,
            radius,
            0.1,
            radius * 4.0,
        );
        Self {
            depth: Framebuffer::new(size, size),
            light_view_projection: projection * view,
        }
    }

    /// World-to-light-clip matrix, shared with the GPU shadow pass.
    pub fn view_projection(&self) -> Mat4 {
        self.light_view_projection
    }

    /// Renders the depth of every object from the light's point of view.
    pub fn render(&mut self, objects: &[Object]) {
        self.depth.clear(Rgb::BLACK);
        for object in objects {
            self.depth.draw_mesh(
                &object.mesh,
                object.transform,
                self.light_view_projection,
                |_| Rgb::BLACK,
            );
        }
    }

    /// True when `world` is visible from the light, or outside the map.
    pub fn is_lit(&self, world: Vec3, normal: Vec3) -> bool {
        if self.depth.width() == 0 || self.depth.height() == 0 {
            return true;
        }
        let clip = self.light_view_projection * (world + normal * NORMAL_BIAS).extend(1.0);
        if clip.w <= 0.0 {
            return true;
        }
        let ndc = clip.truncate() / clip.w;
        if !(0.0..=1.0).contains(&ndc.x)
            || !(0.0..=1.0).contains(&ndc.y)
            || !(0.0..=1.0).contains(&ndc.z)
        {
            return true;
        }
        let width = self.depth.width();
        let height = self.depth.height();
        // Same NDC-to-screen mapping as the rasterizer: y flips because
        // terminal rows grow downward.
        let x = (((ndc.x * 0.5 + 0.5) * width as f32) as usize).min(width - 1);
        let y = (((0.5 - ndc.y * 0.5) * height as f32) as usize).min(height - 1);
        let stored = self.depth.depth()[y * width + x];
        ndc.z - DEPTH_BIAS <= stored
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::light::Material;
    use crate::mesh::Mesh;

    #[test]
    fn cube_casts_a_shadow_below_itself() {
        let mut map = ShadowMap::new(64, Vec3::ZERO, 4.0, Vec3::new(0.0, -1.0, 0.0));
        let cube = Object::new(
            Mesh::cube(),
            Material::DEFAULT,
            Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        );
        map.render(&[cube]);
        assert!(
            !map.is_lit(Vec3::ZERO, Vec3::Y),
            "point under the cube must be shadowed"
        );
        assert!(
            map.is_lit(Vec3::new(3.0, 0.0, 3.0), Vec3::Y),
            "distant point must be lit"
        );
    }

    #[test]
    fn outside_the_map_is_lit() {
        let map = ShadowMap::new(16, Vec3::ZERO, 1.0, Vec3::new(0.0, -1.0, 0.0));
        assert!(map.is_lit(Vec3::new(50.0, 0.0, 50.0), Vec3::Y));
    }

    #[test]
    fn empty_map_is_lit() {
        let mut map = ShadowMap::new(16, Vec3::ZERO, 2.0, Vec3::new(0.0, -1.0, 0.0));
        map.render(&[]);
        assert!(map.is_lit(Vec3::ZERO, Vec3::Y));
    }

    #[test]
    fn zero_sized_map_is_lit() {
        let map = ShadowMap::new(0, Vec3::ZERO, 1.0, Vec3::new(0.0, -1.0, 0.0));
        assert!(map.is_lit(Vec3::ZERO, Vec3::Y));
    }
}
