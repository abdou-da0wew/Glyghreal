//! ANSI serialization of cell buffers.
//!
//! The renderer remembers the previous frame, the cursor position and the last
//! emitted colors, so unchanged cells cost nothing and unchanged attributes are
//! never re-sent. All escapes for a frame go out in a single buffered write.

use std::io::{self, Write};

use crate::buffer::CellBuffer;
use crate::color::Rgb;
use crate::util::push_decimal;

/// Serializes cell buffers into ANSI escape sequences.
#[derive(Debug, Default)]
pub struct Renderer {
    previous: Option<CellBuffer>,
    cursor: Option<(u16, u16)>,
    fg: Option<Rgb>,
    bg: Option<Rgb>,
    scratch: Vec<u8>,
}

impl Renderer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Forces the next draw to repaint every cell.
    pub fn invalidate(&mut self) {
        self.previous = None;
    }

    /// Draws `next` to `out` and returns the number of bytes written.
    pub fn draw<W: Write>(&mut self, out: &mut W, next: &CellBuffer) -> io::Result<usize> {
        let full = match &self.previous {
            Some(previous) => {
                previous.width() != next.width() || previous.height() != next.height()
            }
            None => true,
        };

        let mut bytes = std::mem::take(&mut self.scratch);
        bytes.clear();
        bytes.reserve(next.cells().len() * 8);

        if full {
            // Clear the screen and home the cursor; drop attribute state too.
            bytes.extend_from_slice(b"\x1b[2J\x1b[H");
            self.cursor = Some((0, 0));
            self.fg = None;
            self.bg = None;
        }

        let width = next.width() as usize;
        for (index, cell) in next.cells().iter().enumerate() {
            let changed = full
                || self
                    .previous
                    .as_ref()
                    .is_none_or(|previous| previous.cells()[index] != *cell);
            if !changed {
                continue;
            }

            let x = (index % width) as u16;
            let y = (index / width) as u16;
            self.move_to(&mut bytes, x, y);
            self.set_colors(&mut bytes, cell.fg, cell.bg);
            push_char(&mut bytes, cell.ch);
            // Track where the cursor ends up; None when it wrapped past the
            // row end, since terminals disagree on the pending-wrap state.
            self.cursor = if x + 1 < next.width() {
                Some((x + 1, y))
            } else {
                None
            };
        }

        // Leave a clean attribute state for the next frame and for the shell
        // after the game exits.
        bytes.extend_from_slice(b"\x1b[0m");
        self.fg = None;
        self.bg = None;

        let written = bytes.len();
        out.write_all(&bytes)?;
        out.flush()?;
        self.scratch = bytes;
        self.previous = Some(next.clone());
        Ok(written)
    }

    fn move_to(&mut self, out: &mut Vec<u8>, x: u16, y: u16) {
        if self.cursor == Some((x, y)) {
            return;
        }
        out.extend_from_slice(b"\x1b[");
        push_decimal(out, u32::from(y) + 1);
        out.push(b';');
        push_decimal(out, u32::from(x) + 1);
        out.push(b'H');
        self.cursor = Some((x, y));
    }

    fn set_colors(&mut self, out: &mut Vec<u8>, fg: Rgb, bg: Rgb) {
        if self.fg != Some(fg) {
            fg.push_fg(out);
            self.fg = Some(fg);
        }
        if self.bg != Some(bg) {
            bg.push_bg(out);
            self.bg = Some(bg);
        }
    }
}

fn push_char(out: &mut Vec<u8>, ch: char) {
    let mut encoded = [0u8; 4];
    out.extend_from_slice(ch.encode_utf8(&mut encoded).as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(renderer: &mut Renderer, buffer: &CellBuffer) -> String {
        let mut out = Vec::new();
        renderer.draw(&mut out, buffer).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn first_frame_is_a_full_redraw() {
        let mut renderer = Renderer::new();
        let mut buffer = CellBuffer::new(3, 1);
        buffer.put(0, 0, 'a', Rgb::RED, Rgb::BLACK);
        buffer.put(1, 0, 'b', Rgb::GREEN, Rgb::BLACK);
        buffer.put(2, 0, 'c', Rgb::BLUE, Rgb::BLACK);

        let out = draw(&mut renderer, &buffer);
        assert!(out.starts_with("\x1b[2J\x1b[H"));
        assert!(out.contains('a'));
        assert!(out.contains('b'));
        assert!(out.contains('c'));
    }

    #[test]
    fn identical_frame_emits_only_the_reset() {
        let mut renderer = Renderer::new();
        let buffer = CellBuffer::new(2, 1);
        let _ = draw(&mut renderer, &buffer);
        let out = draw(&mut renderer, &buffer);
        assert_eq!(out, "\x1b[0m");
    }

    #[test]
    fn changed_cell_emits_a_cursor_move() {
        let mut renderer = Renderer::new();
        let mut buffer = CellBuffer::new(4, 2);
        let _ = draw(&mut renderer, &buffer);

        buffer.put(2, 1, 'x', Rgb::WHITE, Rgb::BLACK);
        let out = draw(&mut renderer, &buffer);
        assert!(out.contains("\x1b[2;3H"), "missing cursor move: {out:?}");
        assert!(out.contains('x'));
    }

    #[test]
    fn unchanged_colors_are_not_repeated() {
        let mut renderer = Renderer::new();
        let mut buffer = CellBuffer::new(2, 1);
        buffer.put(0, 0, 'a', Rgb::RED, Rgb::BLACK);
        buffer.put(1, 0, 'b', Rgb::RED, Rgb::BLACK);

        let out = draw(&mut renderer, &buffer);
        assert_eq!(out.matches("\x1b[38;2;255;0;0m").count(), 1);
        assert_eq!(out.matches("\x1b[48;2;0;0;0m").count(), 1);
    }

    #[test]
    fn resize_forces_a_full_redraw() {
        let mut renderer = Renderer::new();
        let buffer = CellBuffer::new(2, 1);
        let _ = draw(&mut renderer, &buffer);

        let resized = CellBuffer::new(1, 2);
        let out = draw(&mut renderer, &resized);
        assert!(out.starts_with("\x1b[2J\x1b[H"));
    }

    #[test]
    fn invalidate_forces_a_full_redraw() {
        let mut renderer = Renderer::new();
        let buffer = CellBuffer::new(2, 1);
        let _ = draw(&mut renderer, &buffer);

        renderer.invalidate();
        let out = draw(&mut renderer, &buffer);
        assert!(out.starts_with("\x1b[2J\x1b[H"));
    }
}
