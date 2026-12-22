//! Maps shaded pixels onto terminal cells.
//!
//! Two glyph strategies share the same block sampling: a luminance ramp and
//! font coverage matching. Optional ordered dithering or error diffusion
//! decides how much ink a cell should carry before matching, and colors can be
//! quantized to the terminal's color depth.

use glyghreal_terminal::{CellBuffer, ColorDepth, Rgb};

use crate::dither::{DitherMode, ThresholdMap};
use crate::glyph::{GRID_HEIGHT, GRID_SIZE, GRID_WIDTH, GlyphSet};
use crate::raster::Framebuffer;

/// Luminance ramp from darkest to brightest character.
pub const DEFAULT_RAMP: &[char] = &[' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'];

/// Ordered-dither amplitude, about one step of a ten-level ramp.
pub const DITHER_AMPLITUDE: f32 = 0.1;

/// How a cell's glyph is chosen.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GlyphMode {
    /// A single character from the luminance ramp.
    Ramp,
    /// The font glyph whose shape best matches the cell.
    Coverage,
}

impl GlyphMode {
    /// Cycles to the next mode, for demo controls.
    pub fn next(self) -> Self {
        match self {
            Self::Ramp => Self::Coverage,
            Self::Coverage => Self::Ramp,
        }
    }

    /// Short name for overlays.
    pub fn label(self) -> &'static str {
        match self {
            Self::Ramp => "ramp",
            Self::Coverage => "coverage",
        }
    }
}

/// Converts a color framebuffer into terminal cells.
pub struct AsciiMapper {
    ramp: Vec<char>,
    glyphs: GlyphSet,
    mode: GlyphMode,
    dither: DitherMode,
    color_depth: ColorDepth,
    bayer: ThresholdMap,
    blue_noise: ThresholdMap,
    /// Error diffusion row buffers for Floyd-Steinberg.
    errors_current: Vec<f32>,
    errors_next: Vec<f32>,
}

impl AsciiMapper {
    /// Creates a mapper in ramp mode with no dithering.
    pub fn new(ramp: &[char]) -> Self {
        Self {
            ramp: ramp.to_vec(),
            glyphs: GlyphSet::builtin(),
            mode: GlyphMode::Ramp,
            dither: DitherMode::None,
            color_depth: ColorDepth::TrueColor,
            bayer: ThresholdMap::bayer(),
            blue_noise: ThresholdMap::blue_noise(),
            errors_current: Vec::new(),
            errors_next: Vec::new(),
        }
    }

    /// Current glyph strategy.
    pub fn mode(&self) -> GlyphMode {
        self.mode
    }

    /// Switches the glyph strategy.
    pub fn set_mode(&mut self, mode: GlyphMode) {
        self.mode = mode;
    }

    /// Current dithering pattern.
    pub fn dither(&self) -> DitherMode {
        self.dither
    }

    /// Switches the dithering pattern.
    pub fn set_dither(&mut self, dither: DitherMode) {
        self.dither = dither;
    }

    /// Sets the terminal color depth used to quantize cell colors.
    pub fn with_color_depth(mut self, depth: ColorDepth) -> Self {
        self.color_depth = depth;
        self
    }

    /// Terminal color depth used for cell colors.
    pub fn color_depth(&self) -> ColorDepth {
        self.color_depth
    }

    /// The glyph set used for coverage matching.
    pub fn glyphs(&self) -> &GlyphSet {
        &self.glyphs
    }

    /// Thresholds of the active ordered dither pattern, if any.
    pub fn threshold_map(&self) -> Option<&ThresholdMap> {
        match self.dither {
            DitherMode::Bayer => Some(&self.bayer),
            DitherMode::BlueNoise => Some(&self.blue_noise),
            _ => None,
        }
    }

    /// Maps `frame` into `cells`.
    pub fn map(&mut self, frame: &Framebuffer, cells: &mut CellBuffer) {
        let width = cells.width() as usize;
        let height = cells.height() as usize;
        if width == 0 || height == 0 || frame.width() == 0 || frame.height() == 0 {
            return;
        }

        let error_diffusion = self.dither == DitherMode::FloydSteinberg;
        if error_diffusion {
            self.errors_current.clear();
            self.errors_current.resize(width + 2, 0.0);
            self.errors_next.clear();
            self.errors_next.resize(width + 2, 0.0);
        }

        for cell_y in 0..height {
            let y0 = cell_y * frame.height() / height;
            let y1 = ((cell_y + 1) * frame.height() / height)
                .max(y0 + 1)
                .min(frame.height());
            for cell_x in 0..width {
                let x0 = cell_x * frame.width() / width;
                let x1 = ((cell_x + 1) * frame.width() / width)
                    .max(x0 + 1)
                    .min(frame.width());

                let color = block_average(frame, x0, x1, y0, y1);
                let coverage = block_coverage(frame, x0, x1, y0, y1);

                let threshold = match self.dither {
                    DitherMode::Bayer => self.bayer.sample(cell_x, cell_y),
                    DitherMode::BlueNoise => self.blue_noise.sample(cell_x, cell_y),
                    DitherMode::None | DitherMode::FloydSteinberg => 0.5,
                };
                let carried = if error_diffusion {
                    self.errors_current[cell_x + 1]
                } else {
                    0.0
                };
                let target = (color.luminance() + (threshold - 0.5) * DITHER_AMPLITUDE + carried)
                    .clamp(0.0, 1.0);

                let (glyph, ink) = match self.mode {
                    GlyphMode::Ramp => self.ramp_glyph(target),
                    GlyphMode::Coverage => self.glyphs.best_match(&coverage, target),
                };

                if error_diffusion {
                    let error = target - ink;
                    self.errors_current[cell_x + 2] += error * 7.0 / 16.0;
                    self.errors_next[cell_x] += error * 3.0 / 16.0;
                    self.errors_next[cell_x + 1] += error * 5.0 / 16.0;
                    self.errors_next[cell_x + 2] += error * 1.0 / 16.0;
                }

                cells.put(
                    cell_x as u16,
                    cell_y as u16,
                    glyph,
                    color.quantize(self.color_depth),
                    Rgb::BLACK,
                );
            }

            if error_diffusion {
                std::mem::swap(&mut self.errors_current, &mut self.errors_next);
                self.errors_next.fill(0.0);
            }
        }
    }

    /// Picks a ramp character for a `0..=1` value and returns its nominal ink.
    fn ramp_glyph(&self, value: f32) -> (char, f32) {
        let last = self.ramp.len().saturating_sub(1);
        if last == 0 {
            return (self.ramp.first().copied().unwrap_or(' '), 0.0);
        }
        let index = (value.clamp(0.0, 1.0) * last as f32).round() as usize;
        (self.ramp[index], index as f32 / last as f32)
    }
}

impl Default for AsciiMapper {
    fn default() -> Self {
        Self::new(DEFAULT_RAMP)
    }
}

/// Average color of a framebuffer block.
fn block_average(frame: &Framebuffer, x0: usize, x1: usize, y0: usize, y1: usize) -> Rgb {
    let mut sum = [0u32; 3];
    let mut count = 0u32;
    for y in y0..y1 {
        for x in x0..x1 {
            let color = frame.color()[y * frame.width() + x];
            sum[0] += u32::from(color.r);
            sum[1] += u32::from(color.g);
            sum[2] += u32::from(color.b);
            count += 1;
        }
    }
    Rgb::new(
        (sum[0] / count) as u8,
        (sum[1] / count) as u8,
        (sum[2] / count) as u8,
    )
}

/// Luminance coverage of a framebuffer block on the glyph grid.
fn block_coverage(
    frame: &Framebuffer,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
) -> [f32; GRID_SIZE] {
    let mut grid = [0.0f32; GRID_SIZE];
    let block_width = (x1 - x0).max(1);
    let block_height = (y1 - y0).max(1);

    for gy in 0..GRID_HEIGHT {
        let sy0 = y0 + gy * block_height / GRID_HEIGHT;
        let sy1 = (y0 + (gy + 1) * block_height / GRID_HEIGHT)
            .max(sy0 + 1)
            .min(y1);
        for gx in 0..GRID_WIDTH {
            let sx0 = x0 + gx * block_width / GRID_WIDTH;
            let sx1 = (x0 + (gx + 1) * block_width / GRID_WIDTH)
                .max(sx0 + 1)
                .min(x1);
            let mut sum = 0.0;
            let mut count = 0u32;
            for y in sy0..sy1 {
                for x in sx0..sx1 {
                    sum += frame.color()[y * frame.width() + x].luminance();
                    count += 1;
                }
            }
            grid[gy * GRID_WIDTH + gx] = sum / count as f32;
        }
    }
    grid
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;
    use crate::raster::ScreenVertex;

    fn corner(x: f32, y: f32) -> ScreenVertex {
        ScreenVertex {
            x,
            y,
            depth: 0.5,
            inv_w: 1.0,
            world_over_w: Vec3::ZERO,
            normal_over_w: Vec3::Z,
            albedo_over_w: Vec3::ONE,
        }
    }

    fn one_cell(frame: &Framebuffer) -> glyghreal_terminal::Cell {
        let mut cells = CellBuffer::new(1, 1);
        AsciiMapper::default().map(frame, &mut cells);
        *cells.get(0, 0).unwrap()
    }

    #[test]
    fn black_maps_to_space() {
        let frame = Framebuffer::new(1, 1);
        let cell = one_cell(&frame);
        assert_eq!(cell.ch, ' ');
        assert_eq!(cell.fg, Rgb::BLACK);
    }

    #[test]
    fn white_maps_to_the_brightest_glyph() {
        let mut frame = Framebuffer::new(1, 1);
        frame.clear(Rgb::WHITE);
        assert_eq!(one_cell(&frame).ch, '@');
    }

    #[test]
    fn blocks_are_averaged() {
        // 2x1 frame: one black pixel, one white pixel, mapped into one cell.
        let mut frame = Framebuffer::new(2, 1);
        frame.clear(Rgb::BLACK);
        frame.draw_triangle(
            corner(1.0, -1.0),
            corner(3.0, -1.0),
            corner(1.0, 3.0),
            |_| Rgb::WHITE,
        );
        let cell = one_cell(&frame);
        assert_eq!(cell.fg, Rgb::new(127, 127, 127));
        assert_ne!(cell.ch, ' ');
        assert_ne!(cell.ch, '@');
    }

    #[test]
    fn empty_inputs_are_safe() {
        let mut mapper = AsciiMapper::default();
        mapper.map(&Framebuffer::new(0, 0), &mut CellBuffer::new(4, 4));
        mapper.map(&Framebuffer::new(4, 4), &mut CellBuffer::new(0, 0));
    }

    #[test]
    fn coverage_mode_keeps_extremes() {
        let mut mapper = AsciiMapper::default();
        mapper.set_mode(GlyphMode::Coverage);

        let mut cells = CellBuffer::new(1, 1);
        mapper.map(&Framebuffer::new(1, 1), &mut cells);
        assert_eq!(cells.get(0, 0).unwrap().ch, ' ');

        let mut frame = Framebuffer::new(1, 1);
        frame.clear(Rgb::WHITE);
        mapper.map(&frame, &mut cells);
        assert_ne!(cells.get(0, 0).unwrap().ch, ' ');
    }

    /// A uniform gray frame big enough for several cells.
    fn gray_frame() -> Framebuffer {
        let mut frame = Framebuffer::new(32, 16);
        frame.clear(Rgb::new(128, 128, 128));
        frame
    }

    fn glyphs(mapper: &mut AsciiMapper) -> Vec<char> {
        let mut cells = CellBuffer::new(8, 4);
        mapper.map(&gray_frame(), &mut cells);
        cells.cells().iter().map(|cell| cell.ch).collect()
    }

    fn distinct(chars: &[char]) -> usize {
        let mut set: Vec<char> = chars.to_vec();
        set.sort_unstable();
        set.dedup();
        set.len()
    }

    #[test]
    fn no_dither_is_uniform_on_flat_color() {
        assert_eq!(distinct(&glyphs(&mut AsciiMapper::default())), 1);
    }

    #[test]
    fn bayer_breaks_up_flat_color() {
        let mut mapper = AsciiMapper::default();
        mapper.set_dither(DitherMode::Bayer);
        assert!(distinct(&glyphs(&mut mapper)) > 1);
    }

    #[test]
    fn floyd_steinberg_breaks_up_flat_color() {
        let mut mapper = AsciiMapper::default();
        mapper.set_dither(DitherMode::FloydSteinberg);
        assert!(distinct(&glyphs(&mut mapper)) > 1);
    }
}
