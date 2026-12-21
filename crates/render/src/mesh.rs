//! Indexed triangle meshes.

use glyghreal_terminal::Rgb;

use crate::math::{Vec3, vec3};

/// A vertex with a position, a normal and a flat color.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Vertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub color: Rgb,
}

/// An indexed triangle mesh.
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl Mesh {
    /// Builds a mesh from vertices and triangle indices.
    pub fn new(vertices: Vec<Vertex>, indices: Vec<u32>) -> Self {
        Self { vertices, indices }
    }

    /// Unit cube centered on the origin, one color and normal per face.
    pub fn cube() -> Self {
        const HALF: f32 = 0.6;
        let h = HALF;
        let mut mesh = Self::default();

        // +Z front, -Z back, +X right, -X left, +Y top, -Y bottom.
        let faces: [([Vec3; 4], Vec3, Rgb); 6] = [
            (
                [
                    vec3(-h, -h, h),
                    vec3(h, -h, h),
                    vec3(h, h, h),
                    vec3(-h, h, h),
                ],
                Vec3::Z,
                Rgb::new(243, 139, 168),
            ),
            (
                [
                    vec3(h, -h, -h),
                    vec3(-h, -h, -h),
                    vec3(-h, h, -h),
                    vec3(h, h, -h),
                ],
                -Vec3::Z,
                Rgb::new(137, 180, 250),
            ),
            (
                [
                    vec3(h, -h, h),
                    vec3(h, -h, -h),
                    vec3(h, h, -h),
                    vec3(h, h, h),
                ],
                Vec3::X,
                Rgb::new(166, 227, 161),
            ),
            (
                [
                    vec3(-h, -h, -h),
                    vec3(-h, -h, h),
                    vec3(-h, h, h),
                    vec3(-h, h, -h),
                ],
                -Vec3::X,
                Rgb::new(250, 179, 135),
            ),
            (
                [
                    vec3(-h, h, h),
                    vec3(h, h, h),
                    vec3(h, h, -h),
                    vec3(-h, h, -h),
                ],
                Vec3::Y,
                Rgb::new(249, 226, 175),
            ),
            (
                [
                    vec3(-h, -h, -h),
                    vec3(h, -h, -h),
                    vec3(h, -h, h),
                    vec3(-h, -h, h),
                ],
                -Vec3::Y,
                Rgb::new(203, 166, 247),
            ),
        ];

        for (corners, normal, color) in faces {
            mesh.quad(corners, normal, color);
        }
        mesh
    }

    /// Flat square in the XZ plane, `size` units across, facing +Y.
    pub fn plane(size: f32) -> Self {
        let mut mesh = Self::default();
        let h = size * 0.5;
        mesh.quad(
            [
                vec3(-h, 0.0, h),
                vec3(h, 0.0, h),
                vec3(h, 0.0, -h),
                vec3(-h, 0.0, -h),
            ],
            Vec3::Y,
            Rgb::new(49, 50, 68),
        );
        mesh
    }

    /// Appends a quad as two triangles sharing `normal` and `color`.
    fn quad(&mut self, corners: [Vec3; 4], normal: Vec3, color: Rgb) {
        let base = self.vertices.len() as u32;
        for position in corners {
            self.vertices.push(Vertex {
                position,
                normal,
                color,
            });
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Iterates over triangles as vertex triples.
    pub fn triangles(&self) -> impl Iterator<Item = [Vertex; 3]> + '_ {
        self.indices.as_chunks::<3>().0.iter().map(move |triangle| {
            [
                self.vertices[triangle[0] as usize],
                self.vertices[triangle[1] as usize],
                self.vertices[triangle[2] as usize],
            ]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_is_well_formed() {
        let cube = Mesh::cube();
        assert_eq!(cube.vertices.len(), 24);
        assert_eq!(cube.indices.len(), 36);
        assert!(
            cube.indices
                .iter()
                .all(|index| (*index as usize) < cube.vertices.len())
        );
        assert!(
            cube.vertices
                .iter()
                .all(|vertex| (vertex.normal.length() - 1.0).abs() < 1e-5)
        );
    }

    #[test]
    fn cube_has_twelve_triangles() {
        assert_eq!(Mesh::cube().triangles().count(), 12);
    }

    #[test]
    fn plane_faces_up() {
        let plane = Mesh::plane(4.0);
        assert_eq!(plane.vertices.len(), 4);
        assert_eq!(plane.indices.len(), 6);
        assert!(
            plane
                .vertices
                .iter()
                .all(|vertex| vertex.normal == Vec3::Y && vertex.position.y == 0.0)
        );
    }
}
