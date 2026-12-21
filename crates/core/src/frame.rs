use std::time::{Duration, Instant};

/// Wall-clock timing for the main loop.
///
/// [`FrameTimer::tick`] is called once per frame; it returns the time since
/// the previous frame and keeps the running total for animations.
#[derive(Debug, Clone)]
pub struct FrameTimer {
    start: Instant,
    last: Instant,
    delta: Duration,
}

impl FrameTimer {
    /// Starts the clock.
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            start: now,
            last: now,
            delta: Duration::ZERO,
        }
    }

    /// Advances the timer by one frame and returns the frame delta.
    pub fn tick(&mut self) -> Duration {
        let now = Instant::now();
        self.delta = now.duration_since(self.last);
        self.last = now;
        self.delta
    }

    /// Time elapsed since the timer was created.
    pub fn elapsed(&self) -> Duration {
        Instant::now().duration_since(self.start)
    }

    /// Duration of the last completed frame.
    pub fn delta(&self) -> Duration {
        self.delta
    }

    /// Frames per second implied by the last frame delta.
    ///
    /// Returns 0.0 for a zero delta instead of dividing by zero.
    pub fn fps(&self) -> f32 {
        let seconds = self.delta.as_secs_f32();
        if seconds > 0.0 { 1.0 / seconds } else { 0.0 }
    }
}

impl Default for FrameTimer {
    fn default() -> Self {
        Self::new()
    }
}

/// Counts frames over a fixed window and reports a stable FPS estimate.
///
/// A single frame delta is noisy; averaging over a window keeps the on-screen
/// number readable.
#[derive(Debug, Clone)]
pub struct FpsCounter {
    window: Duration,
    frames: u32,
    since: Instant,
    fps: f32,
}

impl FpsCounter {
    /// Default averaging window.
    pub const DEFAULT_WINDOW: Duration = Duration::from_millis(500);

    /// Creates a counter with a custom averaging window.
    pub fn new(window: Duration) -> Self {
        Self {
            window,
            frames: 0,
            since: Instant::now(),
            fps: 0.0,
        }
    }

    /// Records one frame and returns the latest estimate.
    pub fn tick(&mut self) -> f32 {
        self.frames += 1;
        let elapsed = self.since.elapsed();
        if elapsed >= self.window {
            self.fps = self.frames as f32 / elapsed.as_secs_f32();
            self.frames = 0;
            self.since = Instant::now();
        }
        self.fps
    }

    /// The latest computed estimate.
    pub fn fps(&self) -> f32 {
        self.fps
    }
}

impl Default for FpsCounter {
    fn default() -> Self {
        Self::new(Self::DEFAULT_WINDOW)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_delta_does_not_divide_by_zero() {
        let timer = FrameTimer::new();
        assert_eq!(timer.fps(), 0.0);
    }

    #[test]
    fn tick_reports_monotonic_elapsed() {
        let mut timer = FrameTimer::new();
        let delta = timer.tick();
        assert!(timer.elapsed() >= delta);
    }

    #[test]
    fn fps_counter_holds_last_value_until_window_elapses() {
        let mut counter = FpsCounter::new(Duration::MAX);
        assert_eq!(counter.tick(), 0.0);
        assert_eq!(counter.fps(), 0.0);
    }
}
