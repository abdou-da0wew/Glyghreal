//! Wavefront OBJ loading.
//!
//! Only geometry is read: `v` positions and `f` faces. Normals, texture
//! coordinates and materials are ignored for now; vertex color comes from
//! [`DEFAULT_COLOR`] and shading is driven by the renderer's lights.

use std::fmt;
use std::io;

use glyghreal_terminal::Rgb;

use crate::math::Vec3;
use crate::mesh::{Mesh, Vertex};

/// Color given to every vertex read from an OBJ file.
pub const DEFAULT_COLOR: Rgb = Rgb::WHITE;

/// Why an OBJ file could not be turned into a mesh.
#[derive(Debug)]
pub enum ObjError {
    /// The file could not be read.
    Io(io::Error),
    /// A line could not be parsed.
    Malformed { line: usize, reason: &'static str },
    /// The file defined no triangles.
    NoFaces,
}

impl fmt::Display for ObjError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read OBJ: {error}"),
            Self::Malformed { line, reason } => write!(f, "malformed OBJ at line {line}: {reason}"),
            Self::NoFaces => write!(f, "OBJ contains no faces"),
        }
    }
}

impl std::error::Error for ObjError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for ObjError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Loads an OBJ file from disk.
pub fn load_obj(path: impl AsRef<std::path::Path>) -> Result<Mesh, ObjError> {
    parse_obj(&std::fs::read_to_string(path)?)
}

/// Parses OBJ text into an indexed triangle mesh.
///
/// Polygons are triangulated as a fan. Face indices may be `v`, `v/vt`,
/// `v//vn` or `v/vt/vn`, and may be negative (relative to the vertices seen so
/// far), as allowed by the format.
pub fn parse_obj(text: &str) -> Result<Mesh, ObjError> {
    let mut positions: Vec<Vec3> = Vec::new();
    let mut mesh = Mesh::default();

    for (index, raw_line) in text.lines().enumerate() {
        let line_number = index + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("v") => {
                let position = parse_position(parts, line_number)?;
                positions.push(position);
            }
            Some("f") => {
                let mut corners = Vec::new();
                for token in parts {
                    let vertex_index = parse_vertex_index(token, positions.len(), line_number)?;
                    corners.push(vertex_index);
                }
                if corners.len() < 3 {
                    return Err(ObjError::Malformed {
                        line: line_number,
                        reason: "a face needs at least 3 vertices",
                    });
                }
                for i in 1..corners.len() - 1 {
                    let triangle = [corners[0], corners[i], corners[i + 1]];
                    // OBJ normals are ignored for now; flat face normals keep
                    // shading correct for polygonal models.
                    let normal = (positions[triangle[1]] - positions[triangle[0]])
                        .cross(positions[triangle[2]] - positions[triangle[0]])
                        .normalize_or_zero();
                    let base = mesh.vertices.len() as u32;
                    for corner in triangle {
                        mesh.vertices.push(Vertex {
                            position: positions[corner],
                            normal,
                            color: DEFAULT_COLOR,
                        });
                    }
                    mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
                }
            }
            // Normals, texture coordinates, objects, groups, materials and the
            // rest are not needed yet.
            _ => {}
        }
    }

    if mesh.indices.is_empty() {
        return Err(ObjError::NoFaces);
    }
    Ok(mesh)
}

fn parse_position<'a>(
    mut parts: impl Iterator<Item = &'a str>,
    line: usize,
) -> Result<Vec3, ObjError> {
    let mut next = |what: &'static str| -> Result<f32, ObjError> {
        parts
            .next()
            .and_then(|value| value.parse().ok())
            .ok_or(ObjError::Malformed { line, reason: what })
    };
    let x = next("vertex needs an x coordinate")?;
    let y = next("vertex needs a y coordinate")?;
    let z = next("vertex needs a z coordinate")?;
    Ok(Vec3::new(x, y, z))
}

/// Resolves one face token to a zero-based position index.
fn parse_vertex_index(token: &str, vertex_count: usize, line: usize) -> Result<usize, ObjError> {
    let raw = token
        .split('/')
        .next()
        .and_then(|value| value.parse::<i64>().ok())
        .ok_or(ObjError::Malformed {
            line,
            reason: "face vertex is not an index",
        })?;
    if raw == 0 {
        return Err(ObjError::Malformed {
            line,
            reason: "OBJ indices are 1-based, 0 is invalid",
        });
    }
    let resolved = if raw > 0 {
        raw - 1
    } else {
        vertex_count as i64 + raw
    };
    if !(0..vertex_count as i64).contains(&resolved) {
        return Err(ObjError::Malformed {
            line,
            reason: "face refers to an undefined vertex",
        });
    }
    Ok(resolved as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quad_becomes_two_triangles() {
        let text = "\
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1 2 3 4
";
        let mesh = parse_obj(text).unwrap();
        assert_eq!(mesh.vertices.len(), 6);
        assert_eq!(mesh.indices, [0, 1, 2, 3, 4, 5]);
        assert_eq!(mesh.triangles().count(), 2);
    }

    #[test]
    fn triangle_normal_follows_winding() {
        let text = "\
v 0 0 0
v 1 0 0
v 0 1 0
f 1 2 3
";
        let mesh = parse_obj(text).unwrap();
        assert_eq!(mesh.vertices[0].normal, crate::math::Vec3::Z);
    }

    #[test]
    fn slash_tokens_are_accepted() {
        let text = "\
v 0 0 0
v 1 0 0
v 0 1 0
f 1/1/1 2/2/2 3/3/3
";
        let mesh = parse_obj(text).unwrap();
        assert_eq!(mesh.indices, [0, 1, 2]);
    }

    #[test]
    fn negative_indices_are_relative() {
        let text = "\
v 0 0 0
v 1 0 0
v 0 1 0
f -3 -2 -1
";
        let mesh = parse_obj(text).unwrap();
        assert_eq!(mesh.indices, [0, 1, 2]);
    }

    #[test]
    fn comments_and_unknown_lines_are_ignored() {
        let text = "\
# a comment
o thing
v 0 0 0
vn 0 0 1
v 1 0 0
v 0 1 0
f 1 2 3 # trailing comment
";
        let mesh = parse_obj(text).unwrap();
        assert_eq!(mesh.indices, [0, 1, 2]);
    }

    #[test]
    fn missing_vertex_is_an_error() {
        let text = "v 0 0 0\nf 1 2 3\n";
        assert!(matches!(parse_obj(text), Err(ObjError::Malformed { .. })));
    }

    #[test]
    fn zero_index_is_an_error() {
        let text = "v 0 0 0\nf 0 0 0\n";
        assert!(matches!(parse_obj(text), Err(ObjError::Malformed { .. })));
    }

    #[test]
    fn truncated_vertex_is_an_error() {
        assert!(matches!(
            parse_obj("v 0 1\n"),
            Err(ObjError::Malformed { .. })
        ));
    }

    #[test]
    fn empty_file_is_an_error() {
        assert!(matches!(parse_obj(""), Err(ObjError::NoFaces)));
    }
}
