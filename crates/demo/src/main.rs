//! glyghreal demo: a small 3D world rendered to terminal cells.
//!
//! Usage: `glyghreal-demo [--frames N] [--model path.gltf]`. With `--frames`
//! the demo exits after N frames (handy for smoke tests); `--model` places a
//! glTF/GLB model in the world. Otherwise it runs until `q`, Esc or Ctrl+C.
//! It needs a real terminal.

use std::error::Error;
use std::io;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyModifiers};
use glyghreal_core::frame::FpsCounter;
use glyghreal_gpu::GpuRenderer;
use glyghreal_render::math::{Mat4, Vec3};
use glyghreal_render::{
    AsciiMapper, Camera, DitherMode, Framebuffer, GlyphMode, Light, LightKind, Material, Mesh,
    Object, Scene, ShadowMap, load_gltf,
};
use glyghreal_terminal::{CellBuffer, CellMetrics, Renderer, Rgb, Screen};

/// Target frame rate for the main loop.
const TARGET_FPS: u32 = 60;
/// Simulation step per frame. Fixed so `--frames N` shows the same state on
/// every machine and on both render paths.
const FIXED_TIMESTEP: f32 = 1.0 / 60.0;
/// Render pixels per cell axis; 4 means each cell averages a 4x4 block.
const SUPERSAMPLE: usize = 4;
/// Vertical field of view in radians.
const FOV_Y: f32 = 60.0 * std::f32::consts::PI / 180.0;
/// Ground plane size in world units.
const GROUND_SIZE: f32 = 14.0;
/// Shadow map resolution in pixels.
const SHADOW_SIZE: usize = 96;
/// Radius of the shadowed area around the origin.
const SHADOW_RADIUS: f32 = 7.0;
/// Direction the sun light travels.
const SUN_DIRECTION: Vec3 = Vec3::new(-0.6, -1.0, -0.4);
/// Background of the status overlay.
const OVERLAY_BG: Rgb = Rgb::new(24, 24, 32);

fn main() -> Result<(), Box<dyn Error>> {
    let options = match Options::parse() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("glyghreal-demo: {message}");
            eprintln!(
                "usage: glyghreal-demo [--frames N] [--model path.gltf|.glb] [--gpu] [--stats] [--dither MODE] [--glyphs MODE]"
            );
            std::process::exit(2);
        }
    };

    // Load models before touching the terminal so bad paths fail cleanly.
    let models = match &options.model {
        Some(path) => load_gltf(path)?,
        None => Vec::new(),
    };

    let timings = run(&options, models)?;
    if let Some(timings) = timings {
        timings.report();
    }
    Ok(())
}

/// Runs the demo and returns per-stage timings when `--stats` is set.
fn run(options: &Options, models: Vec<Object>) -> Result<Option<StageTimings>, Box<dyn Error>> {
    let mut screen = Screen::enter()?;
    let (mut width, mut height) = screen.size();
    let mut buffer = CellBuffer::new(width, height);
    let mut world = World::new(width, height, models, options.gpu)?;
    if let Some(dither) = options.dither {
        world.mapper.set_dither(dither);
    }
    if let Some(glyphs) = options.glyphs {
        world.mapper.set_mode(glyphs);
    }
    let mut renderer = Renderer::new();
    let mut fps = FpsCounter::default();
    let frame_budget = Duration::from_secs_f32(1.0 / TARGET_FPS as f32);
    let mut frames: u64 = 0;
    let mut timings = StageTimings::default();

    loop {
        let frame_start = Instant::now();

        match handle_input()? {
            Action::Quit => break,
            Action::CycleDither => world.cycle_dither(),
            Action::CycleGlyphs => world.cycle_glyphs(),
            Action::None => {}
        }

        if screen.refresh_size()? {
            (width, height) = screen.size();
            buffer.resize(width, height);
            world.resize(width, height);
            renderer.invalidate();
        }

        let fps_now = fps.tick();

        let scene_start = Instant::now();
        world.draw(&mut buffer, FIXED_TIMESTEP, fps_now)?;
        let scene_done = Instant::now();

        renderer.draw(screen.stdout(), &buffer)?;
        let terminal_done = Instant::now();

        timings.scene += scene_done - scene_start;
        timings.terminal += terminal_done - scene_done;
        timings.frame += terminal_done - frame_start;
        timings.frames += 1;

        frames += 1;
        if options.frames.is_some_and(|max| frames >= max) {
            break;
        }

        let spent = frame_start.elapsed();
        if spent < frame_budget {
            std::thread::sleep(frame_budget - spent);
        }
    }

    drop(screen);
    Ok(options.stats.then_some(timings))
}

/// Per-stage frame timings collected with `--stats`.
#[derive(Debug, Default)]
struct StageTimings {
    /// Scene update plus GPU rendering and readback.
    scene: Duration,
    /// ANSI formatting and the terminal write.
    terminal: Duration,
    /// Whole frame including input and pacing.
    frame: Duration,
    frames: u64,
}

impl StageTimings {
    /// Prints averages to stderr, after the terminal has been restored.
    fn report(&self) {
        let frames = self.frames.max(1) as f32;
        eprintln!(
            "frames: {} | scene: {:.2} ms | terminal: {:.2} ms | frame: {:.2} ms",
            self.frames,
            self.scene.as_secs_f32() * 1000.0 / frames,
            self.terminal.as_secs_f32() * 1000.0 / frames,
            self.frame.as_secs_f32() * 1000.0 / frames,
        );
    }
}

/// Command line options.
#[derive(Debug, Default)]
struct Options {
    frames: Option<u64>,
    model: Option<PathBuf>,
    gpu: bool,
    stats: bool,
    dither: Option<DitherMode>,
    glyphs: Option<GlyphMode>,
}

impl Options {
    fn parse() -> Result<Self, String> {
        let mut options = Self::default();
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--frames" => {
                    let value = args.next().ok_or("--frames needs a value")?;
                    options.frames = Some(
                        value
                            .parse()
                            .map_err(|_| format!("invalid frame count: {value}"))?,
                    );
                }
                "--model" => {
                    let value = args.next().ok_or("--model needs a path")?;
                    options.model = Some(PathBuf::from(value));
                }
                "--gpu" => options.gpu = true,
                "--stats" => options.stats = true,
                "--dither" => {
                    let value = args.next().ok_or("--dither needs a value")?;
                    options.dither = Some(match value.as_str() {
                        "none" => DitherMode::None,
                        "bayer" => DitherMode::Bayer,
                        "blue-noise" => DitherMode::BlueNoise,
                        "floyd-steinberg" => DitherMode::FloydSteinberg,
                        other => return Err(format!("unknown dither mode: {other}")),
                    });
                }
                "--glyphs" => {
                    let value = args.next().ok_or("--glyphs needs a value")?;
                    options.glyphs = Some(match value.as_str() {
                        "ramp" => GlyphMode::Ramp,
                        "coverage" => GlyphMode::Coverage,
                        other => return Err(format!("unknown glyph mode: {other}")),
                    });
                }
                other => return Err(format!("unknown argument: {other}")),
            }
        }
        Ok(options)
    }
}

/// The world, its shadow map and the per-frame buffers.
struct World {
    scene: Scene,
    shadow: ShadowMap,
    framebuffer: Framebuffer,
    mapper: AsciiMapper,
    metrics: CellMetrics,
    gpu: Option<GpuRenderer>,
    time: f32,
    /// Index of the cube that spins in `scene.objects`.
    spin: usize,
}

impl World {
    fn new(
        width: u16,
        height: u16,
        models: Vec<Object>,
        use_gpu: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let metrics = CellMetrics::default();
        let camera = Camera::new(Vec3::new(4.5, 3.5, 6.0), Vec3::new(0.0, 0.8, 0.0), FOV_Y);
        let mut scene = Scene::new(camera);

        scene.add_light(Light::directional(SUN_DIRECTION, Rgb::WHITE, 0.8));
        scene.add_light(Light::point(
            Vec3::new(2.5, 2.5, 1.5),
            8.0,
            Rgb::new(250, 179, 135),
            2.0,
        ));
        scene.add_light(Light::point(
            Vec3::new(-3.0, 2.0, -1.0),
            8.0,
            Rgb::new(137, 180, 250),
            1.6,
        ));

        scene.add_object(Object::new(
            Mesh::plane(GROUND_SIZE),
            Material {
                albedo: Rgb::new(96, 100, 128),
                roughness: 0.95,
                metallic: 0.0,
            },
            Mat4::IDENTITY,
        ));

        let spin = scene.objects.len();
        scene.add_object(Object::new(
            Mesh::cube(),
            Material {
                albedo: Rgb::WHITE,
                roughness: 0.35,
                metallic: 0.1,
            },
            Mat4::from_translation(Vec3::new(-1.6, 0.6, 0.0)),
        ));
        scene.add_object(Object::new(
            Mesh::cube(),
            Material {
                albedo: Rgb::new(166, 227, 161),
                roughness: 0.8,
                metallic: 0.0,
            },
            Mat4::from_translation(Vec3::new(1.6, 0.5, -1.4)) * Mat4::from_scale(Vec3::splat(0.7)),
        ));
        for object in models {
            scene.add_object(object);
        }

        let mut mapper = AsciiMapper::default().with_color_depth(metrics.color_depth);
        mapper.set_mode(GlyphMode::Coverage);

        let gpu = if use_gpu {
            Some(GpuRenderer::new(
                (width as usize * SUPERSAMPLE) as u32,
                (height as usize * SUPERSAMPLE) as u32,
                SHADOW_SIZE as u32,
            )?)
        } else {
            None
        };

        Ok(Self {
            scene,
            shadow: ShadowMap::new(
                SHADOW_SIZE,
                Vec3::new(0.0, 0.5, 0.0),
                SHADOW_RADIUS,
                SUN_DIRECTION,
            ),
            framebuffer: Framebuffer::new(
                width as usize * SUPERSAMPLE,
                height as usize * SUPERSAMPLE,
            ),
            mapper,
            metrics,
            gpu,
            time: 0.0,
            spin,
        })
    }

    /// Rebuilds the framebuffer after a terminal resize.
    fn resize(&mut self, width: u16, height: u16) {
        self.framebuffer =
            Framebuffer::new(width as usize * SUPERSAMPLE, height as usize * SUPERSAMPLE);
    }

    /// Projection aspect, corrected for non-square terminal cells.
    fn aspect(&self) -> f32 {
        let height = self.framebuffer.height() as f32;
        if height == 0.0 {
            return 1.0;
        }
        self.framebuffer.width() as f32 * self.metrics.aspect() / height
    }

    /// Advances the animation and paints one frame into `buffer`.
    fn draw(
        &mut self,
        buffer: &mut CellBuffer,
        delta_seconds: f32,
        fps: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.time += delta_seconds;
        let angle = self.time * 0.9;

        self.scene.objects[self.spin].transform = Mat4::from_translation(Vec3::new(-1.6, 0.6, 0.0))
            * Mat4::from_rotation_y(angle)
            * Mat4::from_rotation_x(angle * 0.7);

        // Let the warm point light orbit so the moving shadows show up.
        self.scene.lights[1].kind = LightKind::Point {
            position: Vec3::new(2.8 * angle.cos(), 2.2, 2.8 * angle.sin()),
            range: 8.0,
        };

        let aspect = self.aspect();
        let mode = match &mut self.gpu {
            Some(gpu) => {
                let gpu_ascii = self.mapper.mode() == GlyphMode::Coverage
                    && self.mapper.dither() != DitherMode::FloydSteinberg;
                if gpu_ascii {
                    let pixels = (
                        (buffer.width() as usize * SUPERSAMPLE) as u32,
                        (buffer.height() as usize * SUPERSAMPLE) as u32,
                    );
                    gpu.render_cells(
                        &self.scene,
                        &self.shadow,
                        aspect,
                        pixels,
                        &self.mapper,
                        buffer,
                    )?;
                } else {
                    gpu.render(&self.scene, &self.shadow, aspect, &mut self.framebuffer)?;
                    self.mapper.map(&self.framebuffer, buffer);
                }
                "gpu"
            }
            None => {
                self.shadow.render(&self.scene.objects);
                self.scene
                    .draw(&mut self.framebuffer, aspect, Some(&self.shadow));
                self.mapper.map(&self.framebuffer, buffer);
                "cpu"
            }
        };

        let overlay = format!(
            " glyghreal m4 | {mode} | {fps:.0} fps | {}x{} | dither: {} | glyphs: {} | q to quit ",
            buffer.width(),
            buffer.height(),
            self.mapper.dither().label(),
            self.mapper.mode().label(),
        );
        buffer.draw_str(0, 0, &overlay, Rgb::WHITE, OVERLAY_BG);
        Ok(())
    }

    /// Cycles the dithering pattern.
    fn cycle_dither(&mut self) {
        self.mapper.set_dither(self.mapper.dither().next());
    }

    /// Cycles between ramp and coverage glyphs.
    fn cycle_glyphs(&mut self) {
        self.mapper.set_mode(self.mapper.mode().next());
    }
}

/// What a key press asked for.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Action {
    None,
    Quit,
    CycleDither,
    CycleGlyphs,
}

/// Handles pending input.
fn handle_input() -> io::Result<Action> {
    while event::poll(Duration::ZERO)? {
        if let Event::Key(KeyEvent {
            code, modifiers, ..
        }) = event::read()?
        {
            match code {
                KeyCode::Char('q') | KeyCode::Esc => return Ok(Action::Quit),
                KeyCode::Char('c') if modifiers.contains(KeyModifiers::CONTROL) => {
                    return Ok(Action::Quit);
                }
                KeyCode::Char('d') => return Ok(Action::CycleDither),
                KeyCode::Char('g') => return Ok(Action::CycleGlyphs),
                _ => {}
            }
        }
    }
    Ok(Action::None)
}
