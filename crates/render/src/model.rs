//! glTF and GLB model loading.

use std::fmt;
use std::path::Path;

use crate::light::Material;
use crate::math::{Mat4, Vec3};
use crate::mesh::{Mesh, Vertex};
use crate::scene::Object;

/// Why a model could not be loaded.
#[derive(Debug)]
pub enum ModelError {
    /// The file could not be read or parsed.
    Gltf(gltf::Error),
    /// The file contained no triangle meshes.
    NoMeshes,
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gltf(error) => write!(f, "could not load glTF: {error}"),
            Self::NoMeshes => write!(f, "glTF contains no triangle meshes"),
        }
    }
}

impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Gltf(error) => Some(error),
            Self::NoMeshes => None,
        }
    }
}

impl From<gltf::Error> for ModelError {
    fn from(error: gltf::Error) -> Self {
        Self::Gltf(error)
    }
}

/// Loads a glTF (`.gltf`) or binary glTF (`.glb`) file into scene objects.
///
/// Every mesh primitive becomes one object and node hierarchies are
/// flattened into world transforms. Textures are ignored; materials keep
/// their base color, roughness and metallic factors.
pub fn load_gltf(path: impl AsRef<Path>) -> Result<Vec<Object>, ModelError> {
    let (document, buffers, _images) = gltf::import(path)?;
    let mut objects = Vec::new();

    let roots: Vec<gltf::Node> = match document
        .default_scene()
        .or_else(|| document.scenes().next())
    {
        Some(scene) => scene.nodes().collect(),
        None => document.nodes().collect(),
    };
    for node in roots {
        collect_node(node, Mat4::IDENTITY, &buffers, &mut objects);
    }

    if objects.is_empty() {
        return Err(ModelError::NoMeshes);
    }
    Ok(objects)
}

/// Walks one node and its children, accumulating transforms.
fn collect_node(
    node: gltf::Node,
    parent: Mat4,
    buffers: &[gltf::buffer::Data],
    objects: &mut Vec<Object>,
) {
    let transform = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
    if let Some(mesh) = node.mesh() {
        for primitive in mesh.primitives() {
            if let Some(object) = primitive_to_object(&primitive, buffers, transform) {
                objects.push(object);
            }
        }
    }
    for child in node.children() {
        collect_node(child, transform, buffers, objects);
    }
}

/// Converts one mesh primitive into an object, or `None` when it has no
/// positions (lines and points, for example).
fn primitive_to_object(
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
    transform: Mat4,
) -> Option<Object> {
    let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
    let positions: Vec<Vec3> = reader.read_positions()?.map(Vec3::from_array).collect();
    if positions.is_empty() {
        return None;
    }
    let normals: Option<Vec<Vec3>> = reader
        .read_normals()
        .map(|normals| normals.map(Vec3::from_array).collect());
    let indices: Vec<u32> = match reader.read_indices() {
        Some(indices) => indices.into_u32().collect(),
        None => (0..positions.len() as u32).collect(),
    };

    let pbr = primitive.material().pbr_metallic_roughness();
    let base = pbr.base_color_factor();
    let color = crate::light::linear_to_rgb([base[0], base[1], base[2]]);

    let vertices = positions
        .iter()
        .enumerate()
        .map(|(index, position)| Vertex {
            position: *position,
            normal: normals.as_ref().map_or(Vec3::Y, |normals| normals[index]),
            color,
        })
        .collect();

    Some(Object::new(
        Mesh::new(vertices, indices),
        Material {
            albedo: color,
            roughness: pbr.roughness_factor(),
            metallic: pbr.metallic_factor(),
        },
        transform,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_a_triangle_fixture() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/triangle.gltf");
        let objects = load_gltf(path).unwrap();
        assert_eq!(objects.len(), 1);
        assert_eq!(objects[0].mesh.vertices.len(), 3);
        assert_eq!(objects[0].mesh.indices.len(), 3);
        assert!(
            objects[0]
                .mesh
                .vertices
                .iter()
                .all(|vertex| vertex.normal == Vec3::Z)
        );
    }

    #[test]
    fn missing_file_is_an_error() {
        assert!(matches!(
            load_gltf("/nonexistent/model.gltf"),
            Err(ModelError::Gltf(_))
        ));
    }
}
