//! Software triangle rasterizer with a depth buffer.
//!
//! Interpolation is perspective correct: attributes are interpolated divided
//! by w and reconstructed with the interpolated reciprocal, so world position,
//! normals and color stay exact on large triangles.

use glyghreal_terminal::Rgb;

use crate::math::{Mat4, Vec3, Vec4};
use crate::mesh::Mesh;

/// A triangle vertex in screen space.
///
/// Attribute fields are already divided by the clip-space w; the rasterizer
/// reconstructs them per pixel.
#[derive(Copy, Clone, Debug)]
pub struct ScreenVertex {
    /// Pixel-space x, `0..width`.
    pub x: f32,
    /// Pixel-space y, `0..height`, growing downward.
    pub y: f32,
    /// Normalized device depth, `0..1`, smaller is nearer.
    pub depth: f32,
    /// Reciprocal of the clip-space w.
    pub inv_w: f32,
    /// World position divided by w.
    pub world_over_w: Vec3,
    /// World normal divided by w.
    pub normal_over_w: Vec3,
    /// Albedo divided by w.
    pub albedo_over_w: Vec3,
}

impl ScreenVertex {
    /// Projects a clip-space position into screen space and carries the
    /// surface attributes along.
    ///
    /// Returns `None` for vertices behind the near plane, which are rejected
    /// instead of clipped.
    pub fn from_clip(
        clip: Vec4,
        world: Vec3,
        normal: Vec3,
        albedo: Rgb,
        width: f32,
        height: f32,
    ) -> Option<Self> {
        if clip.w <= 0.0 {
            return None;
        }
        Some(Self::project(
            clip,
            world,
            normal,
            Vec3::new(
                albedo.r as f32 / 255.0,
                albedo.g as f32 / 255.0,
                albedo.b as f32 / 255.0,
            ),
            width,
            height,
        ))
    }

    /// Projects a vertex already known to be in front of the near plane.
    fn project(
        clip: Vec4,
        world: Vec3,
        normal: Vec3,
        albedo: Vec3,
        width: f32,
        height: f32,
    ) -> Self {
        let inv_w = 1.0 / clip.w;
        let ndc = clip.truncate() * inv_w;
        Self {
            x: (ndc.x * 0.5 + 0.5) * width,
            // Terminal rows grow downward while NDC y grows upward.
            y: (0.5 - ndc.y * 0.5) * height,
            depth: ndc.z,
            inv_w,
            world_over_w: world * inv_w,
            normal_over_w: normal * inv_w,
            albedo_over_w: albedo * inv_w,
        }
    }
}

/// One visible pixel handed to the shading callback.
#[derive(Copy, Clone, Debug)]
pub struct Fragment {
    /// World-space position.
    pub world: Vec3,
    /// World-space normal, not normalized.
    pub normal: Vec3,
    /// Interpolated surface color.
    pub albedo: Rgb,
    /// Depth in `0..1`.
    pub depth: f32,
}

/// Color and depth target for the rasterizer.
#[derive(Clone, Debug)]
pub struct Framebuffer {
    width: usize,
    height: usize,
    color: Vec<Rgb>,
    depth: Vec<f32>,
}

impl Framebuffer {
    /// Creates a black framebuffer with an empty depth buffer.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            color: vec![Rgb::BLACK; width * height],
            depth: vec![f32::INFINITY; width * height],
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    /// Row-major color pixels.
    pub fn color(&self) -> &[Rgb] {
        &self.color
    }

    /// Mutable access to the color pixels, for pipelines that fill the
    /// framebuffer from outside the rasterizer (GPU readback, for example).
    pub fn color_mut(&mut self) -> &mut [Rgb] {
        &mut self.color
    }

    /// Row-major depth values, `f32::INFINITY` where nothing was drawn.
    pub fn depth(&self) -> &[f32] {
        &self.depth
    }

    /// Clears color and resets the depth buffer.
    pub fn clear(&mut self, color: Rgb) {
        self.color.fill(color);
        self.depth.fill(f32::INFINITY);
    }

    /// Rasterizes one triangle and shades every visible pixel.
    ///
    /// Vertices may be in either winding order. `shade` runs once per pixel
    /// that passes the depth test.
    pub fn draw_triangle<F>(
        &mut self,
        a: ScreenVertex,
        b: ScreenVertex,
        c: ScreenVertex,
        mut shade: F,
    ) where
        F: FnMut(Fragment) -> Rgb,
    {
        let area = edge(a.x, a.y, b.x, b.y, c.x, c.y);
        if area.abs() < f32::EPSILON {
            return;
        }

        let min_x = a.x.min(b.x).min(c.x).floor().max(0.0) as i32;
        let min_y = a.y.min(b.y).min(c.y).floor().max(0.0) as i32;
        let max_x = a.x.max(b.x).max(c.x).ceil().min(self.width as f32 - 1.0) as i32;
        let max_y = a.y.max(b.y).max(c.y).ceil().min(self.height as f32 - 1.0) as i32;
        if max_x < min_x || max_y < min_y {
            return;
        }

        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let w0 = edge(b.x, b.y, c.x, c.y, px, py);
                let w1 = edge(c.x, c.y, a.x, a.y, px, py);
                let w2 = edge(a.x, a.y, b.x, b.y, px, py);
                let inside =
                    (w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0) || (w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0);
                if !inside {
                    continue;
                }

                let l0 = w0 / area;
                let l1 = w1 / area;
                let l2 = w2 / area;
                let depth = l0 * a.depth + l1 * b.depth + l2 * c.depth;
                let index = y as usize * self.width + x as usize;
                if depth < 0.0 || depth >= self.depth[index] {
                    continue;
                }
                self.depth[index] = depth;

                let inv_w = l0 * a.inv_w + l1 * b.inv_w + l2 * c.inv_w;
                let inv = if inv_w.abs() > f32::EPSILON {
                    1.0 / inv_w
                } else {
                    0.0
                };
                let world = (a.world_over_w * l0 + b.world_over_w * l1 + c.world_over_w * l2) * inv;
                let normal =
                    (a.normal_over_w * l0 + b.normal_over_w * l1 + c.normal_over_w * l2) * inv;
                let albedo =
                    (a.albedo_over_w * l0 + b.albedo_over_w * l1 + c.albedo_over_w * l2) * inv;

                self.color[index] = shade(Fragment {
                    world,
                    normal,
                    albedo: Rgb::new(to_u8(albedo.x), to_u8(albedo.y), to_u8(albedo.z)),
                    depth,
                });
            }
        }
    }

    /// Transforms and draws every triangle of `mesh`.
    ///
    /// Triangles crossing the near plane are clipped, so a large mesh that
    /// extends behind the camera still draws its visible part.
    pub fn draw_mesh<F>(
        &mut self,
        mesh: &Mesh,
        transform: Mat4,
        view_projection: Mat4,
        mut shade: F,
    ) where
        F: FnMut(Fragment) -> Rgb,
    {
        let normal_matrix = transform.inverse().transpose();
        let width = self.width as f32;
        let height = self.height as f32;

        for triangle in mesh.triangles() {
            let world = triangle.map(|vertex| transform.transform_point3(vertex.position));
            let normal = triangle.map(|vertex| normal_matrix.transform_vector3(vertex.normal));
            let clip = world.map(|position| view_projection * position.extend(1.0));

            let (polygon, len) = clip_near([
                ClipVertex {
                    clip: clip[0],
                    world: world[0],
                    normal: normal[0],
                    albedo: color_of(triangle[0]),
                },
                ClipVertex {
                    clip: clip[1],
                    world: world[1],
                    normal: normal[1],
                    albedo: color_of(triangle[1]),
                },
                ClipVertex {
                    clip: clip[2],
                    world: world[2],
                    normal: normal[2],
                    albedo: color_of(triangle[2]),
                },
            ]);
            for index in 1..len.saturating_sub(1) {
                let corners = [polygon[0], polygon[index], polygon[index + 1]];
                let screen = corners.map(|vertex| {
                    ScreenVertex::project(
                        vertex.clip,
                        vertex.world,
                        vertex.normal,
                        vertex.albedo,
                        width,
                        height,
                    )
                });
                self.draw_triangle(screen[0], screen[1], screen[2], &mut shade);
            }
        }
    }
}

/// Vertex color as normalized RGB.
fn color_of(vertex: crate::mesh::Vertex) -> Vec3 {
    Vec3::new(
        vertex.color.r as f32 / 255.0,
        vertex.color.g as f32 / 255.0,
        vertex.color.b as f32 / 255.0,
    )
}

/// A vertex in clip space with its surface attributes, before projection.
#[derive(Copy, Clone, Debug)]
struct ClipVertex {
    clip: Vec4,
    world: Vec3,
    normal: Vec3,
    albedo: Vec3,
}

impl ClipVertex {
    /// Linear blend between two vertices.
    fn lerp(a: Self, b: Self, t: f32) -> Self {
        Self {
            clip: a.clip.lerp(b.clip, t),
            world: a.world.lerp(b.world, t),
            normal: a.normal.lerp(b.normal, t),
            albedo: a.albedo.lerp(b.albedo, t),
        }
    }
}

/// Clips a triangle against the near plane `w >= NEAR`.
///
/// Returns the resulting convex polygon (a triangle becomes at most a quad)
/// and its vertex count, ready to be fanned into triangles.
fn clip_near(triangle: [ClipVertex; 3]) -> ([ClipVertex; 4], usize) {
    /// Vertices with w below this are behind the near plane.
    const NEAR: f32 = 1e-4;

    let mut polygon = [triangle[0]; 4];
    let mut len = 0;
    for index in 0..3 {
        let current = triangle[index];
        let next = triangle[(index + 1) % 3];
        let current_inside = current.clip.w >= NEAR;
        let next_inside = next.clip.w >= NEAR;

        if current_inside {
            polygon[len] = current;
            len += 1;
        }
        if current_inside != next_inside {
            let t = (NEAR - current.clip.w) / (next.clip.w - current.clip.w);
            polygon[len] = ClipVertex::lerp(current, next, t);
            len += 1;
        }
    }
    (polygon, len)
}

/// Signed twice-the-area of the triangle `a, b, p`.
fn edge(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

/// Clamps a `0..=1` component into an 8-bit channel.
fn to_u8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;

    fn vertex(x: f32, y: f32, depth: f32) -> ScreenVertex {
        ScreenVertex {
            x,
            y,
            depth,
            inv_w: 1.0,
            world_over_w: Vec3::new(x, y, 0.0),
            normal_over_w: Vec3::Z,
            albedo_over_w: Vec3::ONE,
        }
    }

    /// A triangle that covers a small framebuffer completely.
    fn covering(depth: f32) -> [ScreenVertex; 3] {
        [
            vertex(-10.0, -10.0, depth),
            vertex(40.0, -10.0, depth),
            vertex(-10.0, 40.0, depth),
        ]
    }

    #[test]
    fn covering_triangle_fills_every_pixel() {
        let mut framebuffer = Framebuffer::new(4, 4);
        framebuffer.clear(Rgb::BLACK);
        let [a, b, c] = covering(0.5);
        framebuffer.draw_triangle(a, b, c, |_| Rgb::RED);
        assert!(framebuffer.color().iter().all(|color| *color == Rgb::RED));
    }

    #[test]
    fn nearer_triangle_wins_the_depth_test() {
        let mut framebuffer = Framebuffer::new(4, 4);
        framebuffer.clear(Rgb::BLACK);

        let [a, b, c] = covering(0.9);
        framebuffer.draw_triangle(a, b, c, |_| Rgb::BLUE);
        let [a, b, c] = covering(0.1);
        framebuffer.draw_triangle(a, b, c, |_| Rgb::RED);
        assert!(framebuffer.color().iter().all(|color| *color == Rgb::RED));

        let [a, b, c] = covering(0.5);
        framebuffer.draw_triangle(a, b, c, |_| Rgb::GREEN);
        assert!(
            framebuffer.color().iter().all(|color| *color == Rgb::RED),
            "a farther triangle must not overwrite a nearer one"
        );
    }

    #[test]
    fn shading_callback_only_runs_for_visible_pixels() {
        let mut framebuffer = Framebuffer::new(4, 4);
        let mut calls = 0;
        let [a, b, c] = covering(0.5);
        framebuffer.draw_triangle(a, b, c, |_| {
            calls += 1;
            Rgb::RED
        });
        assert_eq!(calls, 16);
    }

    #[test]
    fn offscreen_triangle_changes_nothing() {
        let mut framebuffer = Framebuffer::new(4, 4);
        framebuffer.clear(Rgb::BLACK);
        framebuffer.draw_triangle(
            vertex(10.0, 10.0, 0.5),
            vertex(20.0, 10.0, 0.5),
            vertex(10.0, 20.0, 0.5),
            |_| Rgb::RED,
        );
        assert!(framebuffer.color().iter().all(|color| *color == Rgb::BLACK));
    }

    #[test]
    fn degenerate_triangle_is_skipped() {
        let mut framebuffer = Framebuffer::new(4, 4);
        framebuffer.clear(Rgb::BLACK);
        framebuffer.draw_triangle(
            vertex(0.0, 0.0, 0.5),
            vertex(2.0, 2.0, 0.5),
            vertex(4.0, 4.0, 0.5),
            |_| Rgb::RED,
        );
        assert!(framebuffer.color().iter().all(|color| *color == Rgb::BLACK));
    }

    #[test]
    fn empty_framebuffer_is_safe() {
        let mut framebuffer = Framebuffer::new(0, 0);
        let [a, b, c] = covering(0.5);
        framebuffer.draw_triangle(a, b, c, |_| Rgb::RED);
    }

    #[test]
    fn clip_behind_the_near_plane_is_rejected() {
        assert!(
            ScreenVertex::from_clip(
                Vec4::new(0.0, 0.0, 0.5, -1.0),
                Vec3::ZERO,
                Vec3::Z,
                Rgb::RED,
                80.0,
                24.0
            )
            .is_none()
        );
    }

    #[test]
    fn center_of_ndc_is_center_of_screen() {
        let vertex = ScreenVertex::from_clip(
            Vec4::new(0.0, 0.0, 0.5, 1.0),
            Vec3::ZERO,
            Vec3::Z,
            Rgb::RED,
            80.0,
            24.0,
        )
        .unwrap();
        assert_eq!(vertex.x, 40.0);
        assert_eq!(vertex.y, 12.0);
        assert_eq!(vertex.depth, 0.5);
        assert_eq!(vertex.inv_w, 1.0);
    }

    #[test]
    fn attributes_are_pre_divided_by_w() {
        let world = Vec3::new(2.0, 4.0, 6.0);
        let vertex = ScreenVertex::from_clip(
            Vec4::new(0.0, 0.0, 0.5, 2.0),
            world,
            Vec3::Z,
            Rgb::WHITE,
            80.0,
            24.0,
        )
        .unwrap();
        assert_eq!(vertex.inv_w, 0.5);
        assert_eq!(vertex.world_over_w, world * 0.5);
    }

    #[test]
    fn cube_projects_onto_the_screen() {
        let mut framebuffer = Framebuffer::new(80, 24);
        framebuffer.clear(Rgb::BLACK);
        let camera = Camera::new(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, 60f32.to_radians());
        framebuffer.draw_mesh(
            &Mesh::cube(),
            Mat4::IDENTITY,
            camera.view_projection(80.0 / 24.0),
            |fragment| fragment.albedo,
        );

        let covered = framebuffer
            .color()
            .iter()
            .filter(|color| **color != Rgb::BLACK)
            .count();
        assert!(covered > 50, "cube covered only {covered} pixels");
        assert!(framebuffer.depth().iter().any(|depth| depth.is_finite()));
    }

    fn clip_vertex(w: f32) -> ClipVertex {
        ClipVertex {
            clip: Vec4::new(0.0, 0.0, 0.5, w),
            world: Vec3::ZERO,
            normal: Vec3::Z,
            albedo: Vec3::ONE,
        }
    }

    #[test]
    fn near_clipping_cuts_at_the_plane() {
        assert_eq!(clip_near([clip_vertex(1.0); 3]).1, 3);
        assert_eq!(
            clip_near([clip_vertex(1.0), clip_vertex(1.0), clip_vertex(-1.0)]).1,
            4
        );
        assert_eq!(clip_near([clip_vertex(-1.0); 3]).1, 0);
    }

    #[test]
    fn plane_extending_behind_the_camera_still_draws() {
        let mut framebuffer = Framebuffer::new(32, 32);
        framebuffer.clear(Rgb::BLACK);
        let camera = Camera::new(Vec3::new(0.0, 3.0, 8.0), Vec3::ZERO, 60f32.to_radians());
        framebuffer.draw_mesh(
            &Mesh::plane(20.0),
            Mat4::IDENTITY,
            camera.view_projection(1.0),
            |_| Rgb::RED,
        );
        let covered = framebuffer
            .color()
            .iter()
            .filter(|color| **color == Rgb::RED)
            .count();
        assert!(covered > 100, "plane covered only {covered} pixels");
    }
}
