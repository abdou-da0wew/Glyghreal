//! 24-bit color used by terminal cells.

use std::fmt;
use std::sync::OnceLock;

use crate::metrics::ColorDepth;
use crate::util::push_decimal;

/// 24-bit RGB color.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Rgb {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl Rgb {
    pub const BLACK: Self = Self::new(0, 0, 0);
    pub const WHITE: Self = Self::new(255, 255, 255);
    pub const RED: Self = Self::new(255, 0, 0);
    pub const GREEN: Self = Self::new(0, 255, 0);
    pub const BLUE: Self = Self::new(0, 0, 255);
    pub const YELLOW: Self = Self::new(255, 255, 0);

    /// Creates a color from 8-bit channels.
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }

    /// Builds a color from hue, saturation and value.
    ///
    /// `hue` wraps around the color wheel (any real number works),
    /// `saturation` and `value` are clamped to `0.0..=1.0`.
    pub fn from_hsv(hue: f32, saturation: f32, value: f32) -> Self {
        let h = hue.rem_euclid(1.0) * 6.0;
        let s = saturation.clamp(0.0, 1.0);
        let v = value.clamp(0.0, 1.0);

        let sector = h.floor();
        let f = h - sector;
        let p = v * (1.0 - s);
        let q = v * (1.0 - s * f);
        let t = v * (1.0 - s * (1.0 - f));

        let (r, g, b) = match sector as u32 % 6 {
            0 => (v, t, p),
            1 => (q, v, p),
            2 => (p, v, t),
            3 => (p, q, v),
            4 => (t, p, v),
            _ => (v, p, q),
        };
        Self::new(to_channel(r), to_channel(g), to_channel(b))
    }

    /// Perceived brightness (Rec. 709), in `0..=1`.
    pub fn luminance(self) -> f32 {
        (0.2126 * self.r as f32 + 0.7152 * self.g as f32 + 0.0722 * self.b as f32) / 255.0
    }

    /// Snaps the color to what a terminal of the given depth can display.
    pub fn quantize(self, depth: ColorDepth) -> Self {
        match depth {
            ColorDepth::TrueColor => self,
            ColorDepth::Ansi256 => nearest(self, ansi256_palette()),
            ColorDepth::Ansi16 => nearest(self, &ANSI16),
        }
    }
    /// Appends the ANSI 24-bit foreground sequence: `ESC[38;2;r;g;bm`.
    pub fn push_fg(self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"\x1b[38;2;");
        self.push_channels(out);
    }

    /// Appends the ANSI 24-bit background sequence: `ESC[48;2;r;g;bm`.
    pub fn push_bg(self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"\x1b[48;2;");
        self.push_channels(out);
    }

    fn push_channels(self, out: &mut Vec<u8>) {
        push_decimal(out, u32::from(self.r));
        out.push(b';');
        push_decimal(out, u32::from(self.g));
        out.push(b';');
        push_decimal(out, u32::from(self.b));
        out.push(b'm');
    }
}

impl From<(u8, u8, u8)> for Rgb {
    fn from((r, g, b): (u8, u8, u8)) -> Self {
        Self::new(r, g, b)
    }
}

impl From<[u8; 3]> for Rgb {
    fn from([r, g, b]: [u8; 3]) -> Self {
        Self::new(r, g, b)
    }
}

impl fmt::Display for Rgb {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{:02x}{:02x}{:02x}", self.r, self.g, self.b)
    }
}

fn to_channel(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// The 16 standard ANSI colors, using xterm's values.
const ANSI16: [Rgb; 16] = [
    Rgb::new(0, 0, 0),
    Rgb::new(128, 0, 0),
    Rgb::new(0, 128, 0),
    Rgb::new(128, 128, 0),
    Rgb::new(0, 0, 128),
    Rgb::new(128, 0, 128),
    Rgb::new(0, 128, 128),
    Rgb::new(192, 192, 192),
    Rgb::new(128, 128, 128),
    Rgb::new(255, 0, 0),
    Rgb::new(0, 255, 0),
    Rgb::new(255, 255, 0),
    Rgb::new(0, 0, 255),
    Rgb::new(255, 0, 255),
    Rgb::new(0, 255, 255),
    Rgb::new(255, 255, 255),
];

/// The 256-color xterm palette: 16 base colors, a 6x6x6 cube and a gray ramp.
fn ansi256_palette() -> &'static [Rgb; 256] {
    static PALETTE: OnceLock<[Rgb; 256]> = OnceLock::new();
    PALETTE.get_or_init(|| {
        let mut palette = [Rgb::BLACK; 256];
        palette[..16].copy_from_slice(&ANSI16);

        const LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];
        for r in 0..6 {
            for g in 0..6 {
                for b in 0..6 {
                    palette[16 + 36 * r + 6 * g + b] = Rgb::new(LEVELS[r], LEVELS[g], LEVELS[b]);
                }
            }
        }
        for i in 0..24 {
            let value = 8 + 10 * i as u8;
            palette[232 + i] = Rgb::new(value, value, value);
        }
        palette
    })
}

/// Palette a terminal of the given depth can display; empty for truecolor.
pub fn palette(depth: ColorDepth) -> &'static [Rgb] {
    match depth {
        ColorDepth::TrueColor => &[],
        ColorDepth::Ansi256 => ansi256_palette(),
        ColorDepth::Ansi16 => &ANSI16,
    }
}

/// Palette entry closest to `color` in plain RGB distance.
fn nearest<const N: usize>(color: Rgb, palette: &[Rgb; N]) -> Rgb {
    let mut best = palette[0];
    let mut best_distance = u32::MAX;
    for candidate in palette {
        let dr = i32::from(candidate.r) - i32::from(color.r);
        let dg = i32::from(candidate.g) - i32::from(color.g);
        let db = i32::from(candidate.b) - i32::from(color.b);
        let distance = (dr * dr + dg * dg + db * db) as u32;
        if distance < best_distance {
            best_distance = distance;
            best = *candidate;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fg(color: Rgb) -> String {
        let mut out = Vec::new();
        color.push_fg(&mut out);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn formats_single_digit_channels() {
        assert_eq!(fg(Rgb::new(1, 2, 3)), "\x1b[38;2;1;2;3m");
    }

    #[test]
    fn formats_multi_digit_channels() {
        assert_eq!(fg(Rgb::new(10, 99, 255)), "\x1b[38;2;10;99;255m");
    }

    #[test]
    fn background_uses_48() {
        let mut out = Vec::new();
        Rgb::new(255, 128, 0).push_bg(&mut out);
        assert_eq!(String::from_utf8(out).unwrap(), "\x1b[48;2;255;128;0m");
    }

    #[test]
    fn hsv_primaries() {
        assert_eq!(Rgb::from_hsv(0.0, 1.0, 1.0), Rgb::RED);
        assert_eq!(Rgb::from_hsv(1.0 / 3.0, 1.0, 1.0), Rgb::GREEN);
        assert_eq!(Rgb::from_hsv(2.0 / 3.0, 1.0, 1.0), Rgb::BLUE);
    }

    #[test]
    fn hsv_gray_has_equal_channels() {
        let gray = Rgb::from_hsv(0.42, 0.0, 0.5);
        assert_eq!(gray, Rgb::new(128, 128, 128));
    }

    #[test]
    fn hsv_wraps_hue() {
        assert_eq!(Rgb::from_hsv(0.0, 1.0, 1.0), Rgb::from_hsv(3.0, 1.0, 1.0));
    }

    #[test]
    fn luminance_extremes() {
        assert_eq!(Rgb::BLACK.luminance(), 0.0);
        assert!((Rgb::WHITE.luminance() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn luminance_weights_channels() {
        let red = Rgb::new(255, 0, 0).luminance();
        let green = Rgb::new(0, 255, 0).luminance();
        let blue = Rgb::new(0, 0, 255).luminance();
        assert!(green > red && red > blue);
    }

    #[test]
    fn true_color_quantize_is_identity() {
        let color = Rgb::new(12, 34, 56);
        assert_eq!(color.quantize(ColorDepth::TrueColor), color);
    }

    #[test]
    fn ansi16_keeps_primary_colors() {
        assert_eq!(Rgb::RED.quantize(ColorDepth::Ansi16), Rgb::RED);
        assert_eq!(Rgb::BLACK.quantize(ColorDepth::Ansi16), Rgb::BLACK);
        assert_eq!(Rgb::WHITE.quantize(ColorDepth::Ansi16), Rgb::WHITE);
    }

    #[test]
    fn ansi16_snaps_near_colors() {
        assert_eq!(Rgb::new(250, 5, 5).quantize(ColorDepth::Ansi16), Rgb::RED);
    }

    #[test]
    fn ansi256_keeps_cube_colors() {
        // 95, 135 and 175 are exact levels of the color cube.
        let color = Rgb::new(95, 135, 175);
        assert_eq!(color.quantize(ColorDepth::Ansi256), color);
    }

    #[test]
    fn ansi256_keeps_gray_ramp_colors() {
        let gray = Rgb::new(128, 128, 128);
        assert_eq!(gray.quantize(ColorDepth::Ansi256), gray);
    }

    #[test]
    fn palette_matches_depth() {
        assert!(palette(ColorDepth::TrueColor).is_empty());
        assert_eq!(palette(ColorDepth::Ansi256).len(), 256);
        assert_eq!(palette(ColorDepth::Ansi16).len(), 16);
    }

    #[test]
    fn display_is_hex() {
        assert_eq!(Rgb::new(255, 128, 0).to_string(), "#ff8000");
    }
}
