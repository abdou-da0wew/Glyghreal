//! Rendering pipeline for glyghreal: software rasterizer, camera, meshes and
//! the ASCII mapping stage that turns shaded pixels into terminal cells.

pub mod ascii;
pub mod camera;
pub mod light;
pub mod math;
pub mod mesh;
pub mod obj;
pub mod raster;

pub use ascii::{AsciiMapper, DEFAULT_RAMP};
pub use camera::Camera;
pub use light::{Light, LightKind, Material};
pub use mesh::{Mesh, Vertex};
pub use raster::{Framebuffer, ScreenVertex};
