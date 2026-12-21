//! Indexed triangle meshes.

use glyghreal_terminal::Rgb;

use crate::math::{Vec3, vec3};

/// A vertex with a position and a flat color.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Vertex {
    pub position: Vec3,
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

    /// Unit cube centered on the origin, one color per face.
    ///
    /// Each face owns its four vertices so colors stay flat across the face
    /// instead of bleeding between neighboring faces.
    pub fn cube() -> Self {
        const HALF: f32 = 0.6;
        let h = HALF;
        let mut mesh = Self::default();

        // +Z front, -Z back, +X right, -X left, +Y top, -Y bottom.
        let faces: [([Vec3; 4], Rgb); 6] = [
            (
                [
                    vec3(-h, -h, h),
                    vec3(h, -h, h),
                    vec3(h, h, h),
                    vec3(-h, h, h),
                ],
                Rgb::new(243, 139, 168), // Catppuccin red
            ),
            (
                [
                    vec3(h, -h, -h),
                    vec3(-h, -h, -h),
                    vec3(-h, h, -h),
                    vec3(h, h, -h),
                ],
                Rgb::new(137, 180, 250), // blue
            ),
            (
                [
                    vec3(h, -h, h),
                    vec3(h, -h, -h),
                    vec3(h, h, -h),
                    vec3(h, h, h),
                ],
                Rgb::new(166, 227, 161), // green
            ),
            (
                [
                    vec3(-h, -h, -h),
                    vec3(-h, -h, h),
                    vec3(-h, h, h),
                    vec3(-h, h, -h),
                ],
                Rgb::new(250, 179, 135), // peach
            ),
            (
                [
                    vec3(-h, h, h),
                    vec3(h, h, h),
                    vec3(h, h, -h),
                    vec3(-h, h, -h),
                ],
                Rgb::new(249, 226, 175), // yellow
            ),
            (
                [
                    vec3(-h, -h, -h),
                    vec3(h, -h, -h),
                    vec3(h, -h, h),
                    vec3(-h, -h, h),
                ],
                Rgb::new(203, 166, 247), // mauve
            ),
        ];

        for (corners, color) in faces {
            let base = mesh.vertices.len() as u32;
            for position in corners {
                mesh.vertices.push(Vertex { position, color });
            }
            mesh.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        mesh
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
    }

    #[test]
    fn cube_has_twelve_triangles() {
        assert_eq!(Mesh::cube().triangles().count(), 12);
    }
}
