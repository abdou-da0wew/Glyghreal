//! Cell grid that backs the terminal viewport.

use crate::color::Rgb;

/// One terminal cell: a character plus explicit foreground and background colors.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    pub ch: char,
    pub fg: Rgb,
    pub bg: Rgb,
}

impl Cell {
    /// A blank cell with white text on black.
    pub const BLANK: Self = Self {
        ch: ' ',
        fg: Rgb::WHITE,
        bg: Rgb::BLACK,
    };

    /// Creates a cell from its parts.
    pub const fn new(ch: char, fg: Rgb, bg: Rgb) -> Self {
        Self { ch, fg, bg }
    }
}

impl Default for Cell {
    fn default() -> Self {
        Self::BLANK
    }
}

/// A fixed-size grid of cells covering the terminal viewport.
#[derive(Clone, Debug)]
pub struct CellBuffer {
    width: u16,
    height: u16,
    cells: Vec<Cell>,
}

impl CellBuffer {
    /// Creates a buffer filled with blank cells.
    pub fn new(width: u16, height: u16) -> Self {
        Self {
            width,
            height,
            cells: vec![Cell::BLANK; width as usize * height as usize],
        }
    }

    pub fn width(&self) -> u16 {
        self.width
    }

    pub fn height(&self) -> u16 {
        self.height
    }

    /// Resizes the buffer and clears it. Returns true when the size changed.
    pub fn resize(&mut self, width: u16, height: u16) -> bool {
        if self.width == width && self.height == height {
            return false;
        }
        self.width = width;
        self.height = height;
        self.cells.clear();
        self.cells
            .resize(width as usize * height as usize, Cell::BLANK);
        true
    }

    /// Resets every cell to blank.
    pub fn clear(&mut self) {
        self.cells.fill(Cell::BLANK);
    }

    /// Fills every cell with `cell`.
    pub fn fill(&mut self, cell: Cell) {
        self.cells.fill(cell);
    }

    /// Reads a cell, or `None` when the coordinate is outside the buffer.
    pub fn get(&self, x: u16, y: u16) -> Option<&Cell> {
        self.index(x, y).map(|index| &self.cells[index])
    }

    /// Writes a cell. Out-of-bounds coordinates are ignored.
    pub fn set(&mut self, x: u16, y: u16, cell: Cell) {
        if let Some(index) = self.index(x, y) {
            self.cells[index] = cell;
        }
    }

    /// Writes one character with the given colors.
    pub fn put(&mut self, x: u16, y: u16, ch: char, fg: Rgb, bg: Rgb) {
        self.set(x, y, Cell::new(ch, fg, bg));
    }

    /// Draws `text` starting at `(x, y)`, clipping at the buffer edges.
    pub fn draw_str(&mut self, x: u16, y: u16, text: &str, fg: Rgb, bg: Rgb) {
        for (offset, ch) in text.chars().enumerate() {
            let Some(cx) = x.checked_add(offset as u16) else {
                break;
            };
            if cx >= self.width {
                break;
            }
            self.put(cx, y, ch, fg, bg);
        }
    }

    /// The cells in row-major order.
    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    fn index(&self, x: u16, y: u16) -> Option<usize> {
        if x < self.width && y < self.height {
            Some(y as usize * self.width as usize + x as usize)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_and_get_round_trip() {
        let mut buffer = CellBuffer::new(4, 3);
        buffer.put(2, 1, 'x', Rgb::RED, Rgb::BLACK);
        let cell = buffer.get(2, 1).unwrap();
        assert_eq!(cell.ch, 'x');
        assert_eq!(cell.fg, Rgb::RED);
    }

    #[test]
    fn out_of_bounds_is_ignored() {
        let mut buffer = CellBuffer::new(2, 2);
        buffer.put(5, 5, 'x', Rgb::WHITE, Rgb::BLACK);
        assert!(buffer.get(5, 5).is_none());
        assert!(buffer.cells().iter().all(|cell| cell.ch == ' '));
    }

    #[test]
    fn draw_str_clips_at_right_edge() {
        let mut buffer = CellBuffer::new(3, 1);
        buffer.draw_str(1, 0, "abcd", Rgb::WHITE, Rgb::BLACK);
        let text: String = buffer.cells().iter().map(|cell| cell.ch).collect();
        assert_eq!(text, " ab");
    }

    #[test]
    fn draw_str_clips_vertically() {
        let mut buffer = CellBuffer::new(4, 1);
        buffer.draw_str(0, 3, "abcd", Rgb::WHITE, Rgb::BLACK);
        assert!(buffer.cells().iter().all(|cell| cell.ch == ' '));
    }

    #[test]
    fn resize_reports_change_and_clears() {
        let mut buffer = CellBuffer::new(2, 2);
        buffer.put(0, 0, 'x', Rgb::WHITE, Rgb::BLACK);
        assert!(!buffer.resize(2, 2));
        assert!(buffer.resize(3, 1));
        assert_eq!(buffer.width(), 3);
        assert_eq!(buffer.height(), 1);
        assert!(buffer.cells().iter().all(|cell| cell.ch == ' '));
    }
}
