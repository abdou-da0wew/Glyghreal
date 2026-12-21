//! Software triangle rasterizer with a depth buffer.

use glyghreal_terminal::Rgb;

use crate::math::{Mat4, Vec4};
use crate::mesh::Mesh;

/// A triangle vertex in screen space.
#[derive(Copy, Clone, Debug)]
pub struct ScreenVertex {
    /// Pixel-space x, `0..width`.
    pub x: f32,
    /// Pixel-space y, `0..height`, growing downward.
    pub y: f32,
    /// Normalized device depth, `0..1`, smaller is nearer.
    pub depth: f32,
    pub color: Rgb,
}

impl ScreenVertex {
    /// Projects a clip-space position into screen space.
    ///
    /// Returns `None` for vertices behind the near plane, which M1 rejects
    /// instead of clipping.
    pub fn from_clip(clip: Vec4, width: f32, height: f32, color: Rgb) -> Option<Self> {
        if clip.w <= 0.0 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        Some(Self {
            x: (ndc.x * 0.5 + 0.5) * width,
            // Terminal rows grow downward while NDC y grows upward.
            y: (0.5 - ndc.y * 0.5) * height,
            depth: ndc.z,
            color,
        })
    }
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

    /// Row-major depth values, `f32::INFINITY` where nothing was drawn.
    pub fn depth(&self) -> &[f32] {
        &self.depth
    }

    /// Clears color and resets the depth buffer.
    pub fn clear(&mut self, color: Rgb) {
        self.color.fill(color);
        self.depth.fill(f32::INFINITY);
    }

    /// Rasterizes one triangle with a depth test.
    ///
    /// Vertices may be in either winding order. Colors are interpolated
    /// affinely; perspective-correct interpolation arrives with textures.
    pub fn draw_triangle(&mut self, a: ScreenVertex, b: ScreenVertex, c: ScreenVertex) {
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
                if depth >= 0.0 && depth < self.depth[index] {
                    self.depth[index] = depth;
                    self.color[index] = mix3(l0, a.color, l1, b.color, l2, c.color);
                }
            }
        }
    }

    /// Transforms and draws every triangle of `mesh`.
    pub fn draw_mesh(&mut self, mesh: &Mesh, transform: Mat4, view_projection: Mat4) {
        let mvp = view_projection * transform;
        let width = self.width as f32;
        let height = self.height as f32;
        for triangle in mesh.triangles() {
            let clip = triangle.map(|vertex| mvp * vertex.position.extend(1.0));
            let (Some(a), Some(b), Some(c)) = (
                ScreenVertex::from_clip(clip[0], width, height, triangle[0].color),
                ScreenVertex::from_clip(clip[1], width, height, triangle[1].color),
                ScreenVertex::from_clip(clip[2], width, height, triangle[2].color),
            ) else {
                continue;
            };
            self.draw_triangle(a, b, c);
        }
    }
}

/// Signed twice-the-area of the triangle `a, b, p`.
fn edge(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

/// Interpolates three colors with barycentric weights.
fn mix3(l0: f32, c0: Rgb, l1: f32, c1: Rgb, l2: f32, c2: Rgb) -> Rgb {
    let channel = |a: u8, b: u8, c: u8| {
        (l0 * a as f32 + l1 * b as f32 + l2 * c as f32).clamp(0.0, 255.0) as u8
    };
    Rgb::new(
        channel(c0.r, c1.r, c2.r),
        channel(c0.g, c1.g, c2.g),
        channel(c0.b, c1.b, c2.b),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;
    use crate::math::Vec3;

    /// A triangle that covers a small framebuffer completely.
    fn covering(depth: f32, color: Rgb) -> [ScreenVertex; 3] {
        [
            ScreenVertex {
                x: -10.0,
                y: -10.0,
                depth,
                color,
            },
            ScreenVertex {
                x: 40.0,
                y: -10.0,
                depth,
                color,
            },
            ScreenVertex {
                x: -10.0,
                y: 40.0,
                depth,
                color,
            },
        ]
    }

    #[test]
    fn covering_triangle_fills_every_pixel() {
        let mut framebuffer = Framebuffer::new(4, 4);
        framebuffer.clear(Rgb::BLACK);
        let [a, b, c] = covering(0.5, Rgb::RED);
        framebuffer.draw_triangle(a, b, c);
        assert!(framebuffer.color().iter().all(|color| *color == Rgb::RED));
    }

    #[test]
    fn nearer_triangle_wins_the_depth_test() {
        let mut framebuffer = Framebuffer::new(4, 4);
        framebuffer.clear(Rgb::BLACK);

        let [a, b, c] = covering(0.9, Rgb::BLUE);
        framebuffer.draw_triangle(a, b, c);
        let [a, b, c] = covering(0.1, Rgb::RED);
        framebuffer.draw_triangle(a, b, c);
        assert!(framebuffer.color().iter().all(|color| *color == Rgb::RED));

        let [a, b, c] = covering(0.5, Rgb::GREEN);
        framebuffer.draw_triangle(a, b, c);
        assert!(
            framebuffer.color().iter().all(|color| *color == Rgb::RED),
            "a farther triangle must not overwrite a nearer one"
        );
    }

    #[test]
    fn offscreen_triangle_changes_nothing() {
        let mut framebuffer = Framebuffer::new(4, 4);
        framebuffer.clear(Rgb::BLACK);
        let far = |x: f32, y: f32| ScreenVertex {
            x,
            y,
            depth: 0.5,
            color: Rgb::RED,
        };
        framebuffer.draw_triangle(far(10.0, 10.0), far(20.0, 10.0), far(10.0, 20.0));
        assert!(framebuffer.color().iter().all(|color| *color == Rgb::BLACK));
    }

    #[test]
    fn degenerate_triangle_is_skipped() {
        let mut framebuffer = Framebuffer::new(4, 4);
        framebuffer.clear(Rgb::BLACK);
        let point = |x: f32, y: f32| ScreenVertex {
            x,
            y,
            depth: 0.5,
            color: Rgb::RED,
        };
        framebuffer.draw_triangle(point(0.0, 0.0), point(2.0, 2.0), point(4.0, 4.0));
        assert!(framebuffer.color().iter().all(|color| *color == Rgb::BLACK));
    }

    #[test]
    fn empty_framebuffer_is_safe() {
        let mut framebuffer = Framebuffer::new(0, 0);
        let [a, b, c] = covering(0.5, Rgb::RED);
        framebuffer.draw_triangle(a, b, c);
    }

    #[test]
    fn clip_behind_the_near_plane_is_rejected() {
        assert!(
            ScreenVertex::from_clip(Vec4::new(0.0, 0.0, 0.5, -1.0), 80.0, 24.0, Rgb::RED).is_none()
        );
    }

    #[test]
    fn center_of_ndc_is_center_of_screen() {
        let vertex =
            ScreenVertex::from_clip(Vec4::new(0.0, 0.0, 0.5, 1.0), 80.0, 24.0, Rgb::RED).unwrap();
        assert_eq!(vertex.x, 40.0);
        assert_eq!(vertex.y, 12.0);
        assert_eq!(vertex.depth, 0.5);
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
        );

        let covered = framebuffer
            .color()
            .iter()
            .filter(|color| **color != Rgb::BLACK)
            .count();
        assert!(covered > 50, "cube covered only {covered} pixels");
        assert!(framebuffer.depth().iter().any(|depth| depth.is_finite()));
    }
}
