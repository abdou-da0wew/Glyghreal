//! Rendering pipeline for Glyghreal: software rasterizer, camera, meshes,
//! lights, shadows, glTF/OBJ loading, ASCII glyph matching and the terminal
//! cell mapping stage.

pub mod ascii;
pub mod camera;
pub mod dither;
mod font;
pub mod glyph;
pub mod light;
pub mod math;
pub mod mesh;
pub mod model;
pub mod obj;
pub mod raster;
pub mod scene;
pub mod shadow;

pub use ascii::{AsciiMapper, DEFAULT_RAMP, GlyphMode};
pub use camera::Camera;
pub use dither::DitherMode;
pub use glyph::GlyphSet;
pub use light::{Light, LightKind, Material};
pub use mesh::{Mesh, Vertex};
pub use model::load_gltf;
pub use raster::{Fragment, Framebuffer, ScreenVertex};
pub use scene::{Object, Scene};
pub use shadow::ShadowMap;
