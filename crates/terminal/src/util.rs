//! Small shared helpers for ANSI serialization.

/// Appends `value` in decimal to `out`.
pub(crate) fn push_decimal(out: &mut Vec<u8>, value: u32) {
    let mut digits = [0u8; 10];
    let mut len = 0;
    let mut remaining = value;
    loop {
        digits[len] = b'0' + (remaining % 10) as u8;
        len += 1;
        remaining /= 10;
        if remaining == 0 {
            break;
        }
    }
    for index in (0..len).rev() {
        out.push(digits[index]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn format(value: u32) -> String {
        let mut out = Vec::new();
        push_decimal(&mut out, value);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn formats_zero() {
        assert_eq!(format(0), "0");
    }

    #[test]
    fn formats_max() {
        assert_eq!(format(u32::MAX), u32::MAX.to_string());
    }

    #[test]
    fn formats_typical() {
        assert_eq!(format(12345), "12345");
    }
}
