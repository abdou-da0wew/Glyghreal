//! glyghreal demo: a spinning cube rendered to terminal cells.
//!
//! Usage: `glyghreal-demo [--frames N]`. With `--frames` the demo exits after
//! N frames (handy for smoke tests); otherwise it runs until `q`, Esc or
//! Ctrl+C. It needs a real terminal.

use std::io;
use std::time::{Duration, Instant};

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyModifiers};
use glyghreal_core::frame::{FpsCounter, FrameTimer};
use glyghreal_render::math::{Mat4, Vec3};
use glyghreal_render::{AsciiMapper, Camera, Framebuffer, Mesh};
use glyghreal_terminal::{CellBuffer, CellMetrics, Renderer, Rgb, Screen};

/// Target frame rate for the main loop.
const TARGET_FPS: u32 = 60;
/// Render pixels per cell axis; 2 means each cell averages a 2x2 block.
const SUPERSAMPLE: usize = 2;
/// Cube rotation speed in radians per second.
const ROTATION_SPEED: f32 = 0.8;
/// Vertical field of view in radians.
const FOV_Y: f32 = 60.0 * std::f32::consts::PI / 180.0;
/// Background color of the 3D view.
const BACKGROUND: Rgb = Rgb::BLACK;
/// Background of the status overlay.
const OVERLAY_BG: Rgb = Rgb::new(24, 24, 32);

fn main() -> io::Result<()> {
    let max_frames = parse_frames_arg();
    let mut screen = Screen::enter()?;
    let (mut width, mut height) = screen.size();
    let metrics = CellMetrics::default();

    let mut buffer = CellBuffer::new(width, height);
    let mut scene = CubeScene::new(width, height, metrics);
    let mut renderer = Renderer::new();
    let mut timer = FrameTimer::new();
    let mut fps = FpsCounter::default();
    let frame_budget = Duration::from_secs_f32(1.0 / TARGET_FPS as f32);
    let mut frames: u64 = 0;

    loop {
        let frame_start = Instant::now();

        if handle_input()? {
            return Ok(());
        }

        if screen.refresh_size()? {
            (width, height) = screen.size();
            buffer.resize(width, height);
            scene.resize(width, height);
            renderer.invalidate();
        }

        timer.tick();
        let fps_now = fps.tick();
        scene.draw(&mut buffer, timer.delta().as_secs_f32(), fps_now);
        renderer.draw(screen.stdout(), &buffer)?;

        frames += 1;
        if max_frames.is_some_and(|max| frames >= max) {
            return Ok(());
        }

        let spent = frame_start.elapsed();
        if spent < frame_budget {
            std::thread::sleep(frame_budget - spent);
        }
    }
}

/// The M1 scene: a rotating cube in front of a perspective camera.
struct CubeScene {
    mesh: Mesh,
    camera: Camera,
    angle: f32,
    framebuffer: Framebuffer,
    mapper: AsciiMapper,
    metrics: CellMetrics,
}

impl CubeScene {
    fn new(cells_width: u16, cells_height: u16, metrics: CellMetrics) -> Self {
        Self {
            mesh: Mesh::cube(),
            camera: Camera::new(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, FOV_Y),
            angle: 0.0,
            framebuffer: Framebuffer::new(
                cells_width as usize * SUPERSAMPLE,
                cells_height as usize * SUPERSAMPLE,
            ),
            mapper: AsciiMapper::default(),
            metrics,
        }
    }

    /// Projection aspect. Cells are usually taller than wide, so the raw
    /// pixel ratio is skewed by the cell aspect to keep the cube square.
    fn aspect(&self) -> f32 {
        let height = self.framebuffer.height() as f32;
        if height == 0.0 {
            return 1.0;
        }
        self.framebuffer.width() as f32 * self.metrics.aspect() / height
    }

    /// Rebuilds the framebuffer after a terminal resize.
    fn resize(&mut self, cells_width: u16, cells_height: u16) {
        self.framebuffer = Framebuffer::new(
            cells_width as usize * SUPERSAMPLE,
            cells_height as usize * SUPERSAMPLE,
        );
    }

    /// Advances the animation and paints one frame into `buffer`.
    fn draw(&mut self, buffer: &mut CellBuffer, delta_seconds: f32, fps: f32) {
        self.angle += delta_seconds * ROTATION_SPEED;
        let transform = Mat4::from_rotation_y(self.angle) * Mat4::from_rotation_x(self.angle * 0.6);

        self.framebuffer.clear(BACKGROUND);
        self.framebuffer.draw_mesh(
            &self.mesh,
            transform,
            self.camera.view_projection(self.aspect()),
        );
        self.mapper.map(&self.framebuffer, buffer);

        let overlay = format!(
            " glyghreal m1 | {fps:.0} fps | {}x{} | {:.1} cpi | q to quit ",
            buffer.width(),
            buffer.height(),
            self.metrics.cpi()
        );
        buffer.draw_str(0, 0, &overlay, Rgb::WHITE, OVERLAY_BG);
    }
}

/// Handles pending input. Returns true when the user asked to quit.
fn handle_input() -> io::Result<bool> {
    while event::poll(Duration::ZERO)? {
        if let Event::Key(KeyEvent {
            code, modifiers, ..
        }) = event::read()?
        {
            match code {
                KeyCode::Char('q') | KeyCode::Esc => return Ok(true),
                KeyCode::Char('c') if modifiers.contains(KeyModifiers::CONTROL) => return Ok(true),
                _ => {}
            }
        }
    }
    Ok(false)
}

/// Parses `--frames N` from the command line.
fn parse_frames_arg() -> Option<u64> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--frames" {
            return args.next().and_then(|value| value.parse().ok());
        }
    }
    None
}
