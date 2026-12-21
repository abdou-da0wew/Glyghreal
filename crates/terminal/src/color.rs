//! 24-bit color used by terminal cells.

use std::fmt;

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
    fn display_is_hex() {
        assert_eq!(Rgb::new(255, 128, 0).to_string(), "#ff8000");
    }
}
