//! Glyph coverage matching against the embedded bitmap font.
//!
//! A cell is described by a small luminance grid; every printable ASCII
//! glyph is pre-rendered into the same grid from the 8x8 font. Picking the
//! glyph with the smallest squared difference naturally produces directional
//! characters (`|`, `/`, `-`, `\`) along edges and dense characters in bright
//! regions, without any explicit edge detection.

use crate::font;

/// Width of the coverage grid used for matching.
pub const GRID_WIDTH: usize = 4;
/// Height of the coverage grid used for matching.
pub const GRID_HEIGHT: usize = 8;
/// Number of samples in a coverage grid.
pub const GRID_SIZE: usize = GRID_WIDTH * GRID_HEIGHT;

/// Weight of the ink-amount term in the match error.
const INK_WEIGHT: f32 = 2.0;
/// Only glyphs whose ink is within this distance of the target are tried.
const INK_WINDOW: f32 = 0.25;

/// Glyphs considered by coverage matching.
///
/// Printable ASCII comes from the embedded font. The density blocks are
/// added because no ASCII glyph covers more than about half a cell, which
/// leaves bright, smooth areas matching random dense letters.
const CANDIDATES: &[char] = &[
    ' ', '.', ':', '-', '=', '+', '*', '#', '%', '@', '|', '/', '\\', '_', '~', '░', '▒', '▓', '█',
];

/// Bitmaps for the density blocks.
const BLOCK_BITMAPS: [(char, [u8; 8]); 4] = [
    ('░', [0x11, 0x11, 0x44, 0x44, 0x11, 0x11, 0x44, 0x44]),
    ('▒', [0x55, 0xAA, 0x55, 0xAA, 0x55, 0xAA, 0x55, 0xAA]),
    ('▓', [0xEE, 0xEE, 0xBB, 0xBB, 0xEE, 0xEE, 0xBB, 0xBB]),
    ('█', [0xFF; 8]),
];

/// 8x8 bitmap for a candidate glyph.
fn bitmap(ch: char) -> Option<[u8; 8]> {
    let code = ch as usize;
    if (' ' as usize..='~' as usize).contains(&code) {
        return Some(font::BASIC[code - ' ' as usize]);
    }
    BLOCK_BITMAPS
        .iter()
        .find(|(block, _)| *block == ch)
        .map(|(_, bitmap)| *bitmap)
}

/// One candidate glyph with its downsampled coverage.
#[derive(Copy, Clone, Debug)]
struct Glyph {
    ch: char,
    coverage: [f32; GRID_SIZE],
    /// Mean coverage, i.e. how much ink the glyph puts on the cell.
    ink: f32,
}

/// A glyph exported for GPU matching.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GlyphEntry {
    pub ch: char,
    pub ink: f32,
    pub coverage: [f32; GRID_SIZE],
}

/// The embedded ASCII font, prepared for cell matching.
#[derive(Clone, Debug)]
pub struct GlyphSet {
    /// Sorted by ink so candidates can be found by binary search.
    glyphs: Vec<Glyph>,
}

impl GlyphSet {
    /// Builds the set from the embedded font and the density blocks.
    pub fn builtin() -> Self {
        let mut glyphs: Vec<Glyph> = CANDIDATES
            .iter()
            .filter_map(|&ch| {
                let bitmap = bitmap(ch)?;
                let mut coverage = [0.0f32; GRID_SIZE];
                for y in 0..GRID_HEIGHT {
                    for x in 0..GRID_WIDTH {
                        // Two font columns per grid column keep the cell aspect.
                        let mut sum = 0.0;
                        for offset in 0..2 {
                            let px = x * 2 + offset;
                            if bitmap[y] & (1 << px) != 0 {
                                sum += 1.0;
                            }
                        }
                        coverage[y * GRID_WIDTH + x] = sum / 2.0;
                    }
                }
                let ink = coverage.iter().sum::<f32>() / GRID_SIZE as f32;
                Some(Glyph { ch, coverage, ink })
            })
            .collect();
        glyphs.sort_by(|a, b| a.ink.total_cmp(&b.ink));
        Self { glyphs }
    }

    /// Best matching glyph for a cell, plus the glyph's ink coverage.
    ///
    /// `target_ink` is the dithered luminance the cell should average out to;
    /// only glyphs near that ink level are considered, which keeps the search
    /// small and stops a bright glyph from landing on a dark cell.
    pub fn best_match(&self, cell: &[f32; GRID_SIZE], target_ink: f32) -> (char, f32) {
        let low = self
            .glyphs
            .partition_point(|glyph| glyph.ink < target_ink - INK_WINDOW);
        let high = self
            .glyphs
            .partition_point(|glyph| glyph.ink <= target_ink + INK_WINDOW);
        let candidates = if high > low {
            &self.glyphs[low..high]
        } else {
            &self.glyphs[..]
        };

        let mut best = self.glyphs[0];
        let mut best_error = f32::INFINITY;
        for glyph in candidates {
            let mut error = INK_WEIGHT * (glyph.ink - target_ink).powi(2);
            for (sample, glyph_sample) in cell.iter().zip(glyph.coverage) {
                let difference = sample - glyph_sample;
                error += difference * difference;
            }
            if error < best_error {
                best_error = error;
                best = *glyph;
            }
        }
        (best.ch, best.ink)
    }

    /// All glyphs sorted by ink, for uploading to the GPU.
    pub fn entries(&self) -> Vec<GlyphEntry> {
        self.glyphs
            .iter()
            .map(|glyph| GlyphEntry {
                ch: glyph.ch,
                ink: glyph.ink,
                coverage: glyph.coverage,
            })
            .collect()
    }

    /// Number of glyphs in the set.
    pub fn len(&self) -> usize {
        self.glyphs.len()
    }

    /// True when the set holds no glyphs.
    pub fn is_empty(&self) -> bool {
        self.glyphs.is_empty()
    }
}

impl Default for GlyphSet {
    fn default() -> Self {
        Self::builtin()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_cell_picks_space() {
        let set = GlyphSet::builtin();
        assert_eq!(set.best_match(&[0.0; GRID_SIZE], 0.0).0, ' ');
    }

    #[test]
    fn full_cell_picks_a_dense_glyph() {
        let set = GlyphSet::builtin();
        let (glyph, ink) = set.best_match(&[1.0; GRID_SIZE], 1.0);
        assert_ne!(glyph, ' ');
        assert!(
            ink > 0.5,
            "expected a dense glyph, got {glyph:?} with ink {ink}"
        );
    }

    #[test]
    fn every_glyph_matches_its_own_coverage() {
        let set = GlyphSet::builtin();
        for glyph in &set.glyphs {
            let (matched, _) = set.best_match(&glyph.coverage, glyph.ink);
            let matched = set
                .glyphs
                .iter()
                .find(|candidate| candidate.ch == matched)
                .unwrap();
            assert_eq!(
                matched.coverage, glyph.coverage,
                "glyph {:?} matched {:?} instead",
                glyph.ch, matched.ch
            );
        }
    }

    #[test]
    fn density_blocks_reach_full_coverage() {
        let set = GlyphSet::builtin();
        assert!(
            set.glyphs
                .iter()
                .any(|glyph| glyph.ch == '█' && (glyph.ink - 1.0).abs() < 1e-6)
        );
    }
}
