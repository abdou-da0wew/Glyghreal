//! Physical and logical properties of the terminal display.
//!
//! Terminals speak in cells, but rendering decisions (camera aspect,
//! supersampling, color quantization) depend on how big a cell actually is and
//! how much color it can show. [`CellMetrics`] collects those facts in one
//! place so nothing has to hardcode an 8x16 cell or assume truecolor.

/// Color information a terminal can display.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ColorDepth {
    /// 24-bit direct color.
    TrueColor,
    /// 256-entry palette.
    Ansi256,
    /// 16 ANSI colors.
    Ansi16,
}

impl ColorDepth {
    /// Bits per pixel for this depth.
    pub const fn bits_per_pixel(self) -> u8 {
        match self {
            Self::TrueColor => 24,
            Self::Ansi256 => 8,
            Self::Ansi16 => 4,
        }
    }
}

/// Geometry and color depth of the terminal display.
///
/// The cell size is the glyph box in device pixels and `dpi` is the display
/// resolution, so characters per inch (CPI) follows from the two:
/// `cpi = dpi / cell_width_px`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CellMetrics {
    /// Glyph width in device pixels.
    pub cell_width_px: u32,
    /// Glyph height (line height) in device pixels.
    pub cell_height_px: u32,
    /// Display resolution in dots per inch.
    pub dpi: f32,
    /// Color depth the terminal supports.
    pub color_depth: ColorDepth,
}

impl CellMetrics {
    /// A typical 8x16 monospace cell on a 96 DPI display with truecolor.
    pub const DEFAULT: Self = Self {
        cell_width_px: 8,
        cell_height_px: 16,
        dpi: 96.0,
        color_depth: ColorDepth::TrueColor,
    };

    /// Builds metrics from explicit values.
    pub const fn new(
        cell_width_px: u32,
        cell_height_px: u32,
        dpi: f32,
        color_depth: ColorDepth,
    ) -> Self {
        Self {
            cell_width_px,
            cell_height_px,
            dpi,
            color_depth,
        }
    }

    /// Characters per inch horizontally.
    pub fn cpi(&self) -> f32 {
        if self.cell_width_px == 0 {
            0.0
        } else {
            self.dpi / self.cell_width_px as f32
        }
    }

    /// Lines per inch vertically.
    pub fn lpi(&self) -> f32 {
        if self.cell_height_px == 0 {
            0.0
        } else {
            self.dpi / self.cell_height_px as f32
        }
    }

    /// Width divided by height of one cell, below 1.0 for tall cells.
    pub fn aspect(&self) -> f32 {
        if self.cell_height_px == 0 {
            0.0
        } else {
            self.cell_width_px as f32 / self.cell_height_px as f32
        }
    }

    /// Device pixels covered by one cell.
    pub fn pixels_per_cell(&self) -> u32 {
        self.cell_width_px * self.cell_height_px
    }
}

impl Default for CellMetrics {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_metrics_are_sane() {
        let metrics = CellMetrics::DEFAULT;
        assert_eq!(metrics.aspect(), 0.5);
        assert!((metrics.cpi() - 12.0).abs() < 1e-6);
        assert!((metrics.lpi() - 6.0).abs() < 1e-6);
        assert_eq!(metrics.pixels_per_cell(), 128);
    }

    #[test]
    fn zero_cell_size_does_not_divide_by_zero() {
        let metrics = CellMetrics::new(0, 0, 96.0, ColorDepth::TrueColor);
        assert_eq!(metrics.cpi(), 0.0);
        assert_eq!(metrics.lpi(), 0.0);
        assert_eq!(metrics.aspect(), 0.0);
    }

    #[test]
    fn color_depth_bits() {
        assert_eq!(ColorDepth::TrueColor.bits_per_pixel(), 24);
        assert_eq!(ColorDepth::Ansi256.bits_per_pixel(), 8);
        assert_eq!(ColorDepth::Ansi16.bits_per_pixel(), 4);
    }

    #[test]
    fn cpi_scales_with_dpi() {
        let low = CellMetrics::new(8, 16, 96.0, ColorDepth::TrueColor);
        let high = CellMetrics::new(8, 16, 192.0, ColorDepth::TrueColor);
        assert!((high.cpi() - low.cpi() * 2.0).abs() < 1e-6);
    }
}
