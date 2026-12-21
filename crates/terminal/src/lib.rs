//! Terminal backend: cell buffers, ANSI serialization and raw-mode handling.
//!
//! The renderer emits only the cells that changed since the previous frame,
//! which keeps a mostly-static scene nearly free to draw.

pub mod buffer;
pub mod color;
pub mod metrics;
pub mod renderer;
pub mod screen;
mod util;

pub use buffer::{Cell, CellBuffer};
pub use color::{Rgb, palette};
pub use metrics::{CellMetrics, ColorDepth};
pub use renderer::Renderer;
pub use screen::Screen;
