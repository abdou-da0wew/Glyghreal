//! Maps shaded pixels onto terminal cells.

use glyghreal_terminal::{CellBuffer, Rgb};

use crate::raster::Framebuffer;

/// Luminance ramp from darkest to brightest character.
pub const DEFAULT_RAMP: &[char] = &[' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'];

/// Converts a color framebuffer into terminal cells.
///
/// Each cell averages the framebuffer block it covers: the average color
/// becomes the foreground color and its luminance picks the glyph.
#[derive(Clone, Debug)]
pub struct AsciiMapper {
    ramp: Vec<char>,
}

impl AsciiMapper {
    /// Creates a mapper with a custom ramp, ordered dark to bright.
    pub fn new(ramp: &[char]) -> Self {
        Self {
            ramp: ramp.to_vec(),
        }
    }

    /// Maps `frame` into `cells`.
    pub fn map(&self, frame: &Framebuffer, cells: &mut CellBuffer) {
        let width = cells.width() as usize;
        let height = cells.height() as usize;
        if width == 0 || height == 0 || frame.width() == 0 || frame.height() == 0 {
            return;
        }

        for cell_y in 0..height {
            // Integer block bounds also handle a framebuffer smaller than the
            // cell grid by clamping each block to at least one pixel.
            let y0 = cell_y * frame.height() / height;
            let y1 = ((cell_y + 1) * frame.height() / height)
                .max(y0 + 1)
                .min(frame.height());
            for cell_x in 0..width {
                let x0 = cell_x * frame.width() / width;
                let x1 = ((cell_x + 1) * frame.width() / width)
                    .max(x0 + 1)
                    .min(frame.width());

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

                let color = Rgb::new(
                    (sum[0] / count) as u8,
                    (sum[1] / count) as u8,
                    (sum[2] / count) as u8,
                );
                cells.put(
                    cell_x as u16,
                    cell_y as u16,
                    self.glyph(color.luminance()),
                    color,
                    Rgb::BLACK,
                );
            }
        }
    }

    /// Picks a glyph for a `0..=1` luminance.
    fn glyph(&self, luminance: f32) -> char {
        if self.ramp.is_empty() {
            return ' ';
        }
        let last = self.ramp.len() - 1;
        let index = (luminance.clamp(0.0, 1.0) * last as f32).round() as usize;
        self.ramp[index]
    }
}

impl Default for AsciiMapper {
    fn default() -> Self {
        Self::new(DEFAULT_RAMP)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::ScreenVertex;

    #[test]
    fn black_maps_to_space() {
        let frame = Framebuffer::new(1, 1);
        let mut cells = CellBuffer::new(1, 1);
        AsciiMapper::default().map(&frame, &mut cells);
        let cell = cells.get(0, 0).unwrap();
        assert_eq!(cell.ch, ' ');
        assert_eq!(cell.fg, Rgb::BLACK);
    }

    #[test]
    fn white_maps_to_the_brightest_glyph() {
        let mut frame = Framebuffer::new(1, 1);
        frame.clear(Rgb::WHITE);
        let mut cells = CellBuffer::new(1, 1);
        AsciiMapper::default().map(&frame, &mut cells);
        assert_eq!(cells.get(0, 0).unwrap().ch, '@');
    }

    #[test]
    fn blocks_are_averaged() {
        // 2x1 frame: one black pixel, one white pixel, mapped into one cell.
        let mut frame = Framebuffer::new(2, 1);
        frame.clear(Rgb::BLACK);
        frame.draw_triangle(
            ScreenVertex {
                x: 1.0,
                y: -1.0,
                depth: 0.5,
                color: Rgb::WHITE,
            },
            ScreenVertex {
                x: 3.0,
                y: -1.0,
                depth: 0.5,
                color: Rgb::WHITE,
            },
            ScreenVertex {
                x: 1.0,
                y: 3.0,
                depth: 0.5,
                color: Rgb::WHITE,
            },
        );
        let mut cells = CellBuffer::new(1, 1);
        AsciiMapper::default().map(&frame, &mut cells);
        let cell = cells.get(0, 0).unwrap();
        assert_eq!(cell.fg, Rgb::new(127, 127, 127));
        assert_ne!(cell.ch, ' ');
        assert_ne!(cell.ch, '@');
    }

    #[test]
    fn empty_inputs_are_safe() {
        let frame = Framebuffer::new(0, 0);
        let mut cells = CellBuffer::new(4, 4);
        AsciiMapper::default().map(&frame, &mut cells);
        let mut cells = CellBuffer::new(0, 0);
        AsciiMapper::default().map(&Framebuffer::new(4, 4), &mut cells);
    }
}
