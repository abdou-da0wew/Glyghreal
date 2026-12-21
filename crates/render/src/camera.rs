//! Perspective camera.

use crate::math::{Mat4, Vec3, camera};

/// Default distance to the near clip plane.
pub const DEFAULT_NEAR: f32 = 0.1;
/// Default distance to the far clip plane.
pub const DEFAULT_FAR: f32 = 100.0;

/// A perspective camera looking from `position` at `target`.
#[derive(Copy, Clone, Debug)]
pub struct Camera {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    /// Vertical field of view in radians.
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,
}

impl Camera {
    /// Creates a camera with the default clip planes and `Y` up.
    pub fn new(position: Vec3, target: Vec3, fov_y: f32) -> Self {
        Self {
            position,
            target,
            up: Vec3::Y,
            fov_y,
            near: DEFAULT_NEAR,
            far: DEFAULT_FAR,
        }
    }

    /// World-to-view matrix.
    pub fn view(&self) -> Mat4 {
        camera::rh::view::look_at_mat4(self.position, self.target, self.up)
    }

    /// View-to-clip matrix with depth in `0..=1` and Y up.
    ///
    /// The DirectX-style NDC matches the rasterizer: it keeps depth in `0..=1`
    /// and flips Y only when mapping to terminal rows.
    pub fn projection(&self, aspect: f32) -> Mat4 {
        camera::rh::proj::directx::perspective(self.fov_y, aspect, self.near, self.far)
    }

    /// Combined world-to-clip matrix.
    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        self.projection(aspect) * self.view()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec4;

    #[test]
    fn point_on_the_view_axis_projects_to_the_center() {
        let camera = Camera::new(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, 60f32.to_radians());
        let clip = camera.view_projection(1.5) * Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(clip.w > 0.0);
        let ndc = clip.truncate() / clip.w;
        assert!(ndc.x.abs() < 1e-5, "x: {}", ndc.x);
        assert!(ndc.y.abs() < 1e-5, "y: {}", ndc.y);
        assert!((0.0..=1.0).contains(&ndc.z), "z: {}", ndc.z);
    }

    #[test]
    fn depth_is_wgpu_style() {
        // A point exactly at the near plane maps to z = 0, the far plane to z = 1.
        let camera = Camera::new(Vec3::ZERO, -Vec3::Z, 60f32.to_radians());
        let near = camera.view_projection(1.0) * Vec4::new(0.0, 0.0, -camera.near, 1.0);
        let far = camera.view_projection(1.0) * Vec4::new(0.0, 0.0, -camera.far, 1.0);
        assert!((near.z / near.w).abs() < 1e-4);
        assert!((far.z / far.w - 1.0).abs() < 1e-4);
    }
}
