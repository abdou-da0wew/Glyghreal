//! Terminal ownership: alternate screen, raw input and cursor hiding.

use std::io::{self, Stdout, Write};

use crossterm::terminal;

/// Enters the alternate screen, hides the cursor and clears it.
const ENTER: &[u8] = b"\x1b[?1049h\x1b[?25l\x1b[2J";
/// Resets attributes, shows the cursor and leaves the alternate screen.
const LEAVE: &[u8] = b"\x1b[0m\x1b[?25h\x1b[?1049l";

/// Owns the terminal while the game runs.
///
/// Dropping the screen restores the terminal, and because a panic unwinds by
/// default the restore also happens when the game crashes (unless the panic
/// strategy is `abort`).
pub struct Screen {
    stdout: Stdout,
    width: u16,
    height: u16,
}

impl Screen {
    /// Enters game mode and queries the terminal size.
    pub fn enter() -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        let mut stdout = io::stdout();
        stdout.write_all(ENTER)?;
        stdout.flush()?;
        let (width, height) = terminal::size()?;
        Ok(Self {
            stdout,
            width,
            height,
        })
    }

    /// Current terminal size in cells.
    pub fn size(&self) -> (u16, u16) {
        (self.width, self.height)
    }

    /// Re-queries the terminal size. Returns true when it changed.
    pub fn refresh_size(&mut self) -> io::Result<bool> {
        let (width, height) = terminal::size()?;
        let changed = (width, height) != (self.width, self.height);
        self.width = width;
        self.height = height;
        Ok(changed)
    }

    /// Stdout for the renderer.
    pub fn stdout(&mut self) -> &mut Stdout {
        &mut self.stdout
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        let _ = self.stdout.write_all(LEAVE);
        let _ = self.stdout.flush();
        let _ = terminal::disable_raw_mode();
    }
}
