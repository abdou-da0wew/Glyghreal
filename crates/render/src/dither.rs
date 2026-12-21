//! Dithering patterns.
//!
//! Ordered dithering adds a position-dependent offset before a value is
//! quantized, trading spatial resolution for perceived color depth. Error
//! diffusion is handled by the ASCII mapper because it needs the cell grid,
//! but its mode lives here.

/// Size of the threshold matrices.
pub const MATRIX_SIZE: usize = 8;

/// Which dithering style the ASCII mapper applies.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DitherMode {
    None,
    Bayer,
    BlueNoise,
    FloydSteinberg,
}

impl DitherMode {
    /// Cycles to the next mode, for demo controls.
    pub fn next(self) -> Self {
        match self {
            Self::None => Self::Bayer,
            Self::Bayer => Self::BlueNoise,
            Self::BlueNoise => Self::FloydSteinberg,
            Self::FloydSteinberg => Self::None,
        }
    }

    /// Short name for overlays.
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Bayer => "bayer",
            Self::BlueNoise => "blue-noise",
            Self::FloydSteinberg => "floyd-steinberg",
        }
    }
}

/// An 8x8 threshold matrix with values normalized to `0.0..1.0`.
#[derive(Clone, Debug)]
pub struct ThresholdMap {
    values: [f32; MATRIX_SIZE * MATRIX_SIZE],
}

impl ThresholdMap {
    /// Classic ordered Bayer matrix, built recursively.
    pub fn bayer() -> Self {
        let ranks = bayer_ranks(MATRIX_SIZE);
        let mut values = [0.0f32; MATRIX_SIZE * MATRIX_SIZE];
        for (value, rank) in values.iter_mut().zip(ranks) {
            *value = (rank as f32 + 0.5) / (MATRIX_SIZE * MATRIX_SIZE) as f32;
        }
        Self { values }
    }

    /// Blue-noise-ish matrix from a greedy largest-void ordering.
    ///
    /// Each rank is placed at the position farthest (by a gaussian kernel on a
    /// torus) from every already placed rank, which spreads thresholds evenly
    /// without the visible cross pattern of Bayer.
    pub fn blue_noise() -> Self {
        const SIGMA: f32 = 1.5;
        const SIZE: usize = MATRIX_SIZE;

        let mut occupied = [false; SIZE * SIZE];
        let mut values = [0.0f32; SIZE * SIZE];
        for rank in 0..SIZE * SIZE {
            let mut best = 0;
            let mut best_energy = f32::INFINITY;
            for candidate in 0..SIZE * SIZE {
                if occupied[candidate] {
                    continue;
                }
                let cx = candidate % SIZE;
                let cy = candidate / SIZE;
                let mut energy = 0.0;
                for (placed, taken) in occupied.iter().enumerate() {
                    if !taken {
                        continue;
                    }
                    let dx = torus_distance(cx, placed % SIZE);
                    let dy = torus_distance(cy, placed / SIZE);
                    energy += (-(dx * dx + dy * dy) / (2.0 * SIGMA * SIGMA)).exp();
                }
                if energy < best_energy {
                    best_energy = energy;
                    best = candidate;
                }
            }
            occupied[best] = true;
            values[best] = (rank as f32 + 0.5) / (SIZE * SIZE) as f32;
        }
        Self { values }
    }

    /// Threshold at a cell position, wrapping around the matrix.
    pub fn sample(&self, x: usize, y: usize) -> f32 {
        self.values[(y % MATRIX_SIZE) * MATRIX_SIZE + (x % MATRIX_SIZE)]
    }

    /// The raw thresholds in row-major order.
    pub fn values(&self) -> &[f32; MATRIX_SIZE * MATRIX_SIZE] {
        &self.values
    }
}

/// Signed distance between two coordinates on a wrapped axis.
fn torus_distance(a: usize, b: usize) -> f32 {
    let size = MATRIX_SIZE as f32;
    let direct = (a as f32 - b as f32).abs();
    direct.min(size - direct)
}

/// Bayer ranks for a square power-of-two matrix.
fn bayer_ranks(size: usize) -> Vec<u32> {
    let mut matrix = vec![0u32];
    let mut n = 1;
    while n < size {
        let stride = n * 2;
        let mut next = vec![0u32; stride * stride];
        for y in 0..n {
            for x in 0..n {
                let value = matrix[y * n + x] * 4;
                next[y * stride + x] = value;
                next[y * stride + x + n] = value + 2;
                next[(y + n) * stride + x] = value + 3;
                next[(y + n) * stride + x + n] = value + 1;
            }
        }
        matrix = next;
        n = stride;
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranks(matrix: &ThresholdMap) -> Vec<u32> {
        let mut sorted: Vec<u32> = matrix
            .values
            .iter()
            .map(|value| (value * 64.0).floor() as u32)
            .collect();
        sorted.sort_unstable();
        sorted
    }

    #[test]
    fn bayer_is_a_permutation() {
        assert_eq!(ranks(&ThresholdMap::bayer()), (0..64).collect::<Vec<_>>());
    }

    #[test]
    fn blue_noise_is_a_permutation() {
        assert_eq!(
            ranks(&ThresholdMap::blue_noise()),
            (0..64).collect::<Vec<_>>()
        );
    }

    #[test]
    fn samples_wrap_around() {
        let map = ThresholdMap::bayer();
        assert_eq!(map.sample(0, 0), map.sample(8, 8));
        assert_eq!(map.sample(1, 2), map.sample(9, 10));
    }

    #[test]
    fn patterns_differ() {
        let bayer = ThresholdMap::bayer();
        let blue = ThresholdMap::blue_noise();
        assert_ne!(bayer.values, blue.values);
    }

    #[test]
    fn dither_modes_cycle() {
        let mut mode = DitherMode::None;
        for _ in 0..4 {
            mode = mode.next();
        }
        assert_eq!(mode, DitherMode::None);
    }
}
