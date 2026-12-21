//! Headless GPU frame: renders a small lit scene through the Rust shaders and
//! prints the ASCII result. No display or terminal size is needed.
//!
//! Run with `cargo run -p glyghreal-gpu --example frame`.

use glyghreal_gpu::GpuRenderer;
use glyghreal_render::math::{Mat4, Vec3};
use glyghreal_render::{
    AsciiMapper, Camera, Framebuffer, GlyphMode, Light, Material, Mesh, Object, Scene, ShadowMap,
};
use glyghreal_terminal::{CellBuffer, Rgb};

/// Pixels per terminal cell in the test grid.
const PIXEL_SCALE: usize = 4;
/// Cell grid of the printed frame.
const CELLS: (u16, u16) = (48, 16);
/// Shadow map resolution.
const SHADOW_SIZE: usize = 96;
/// Direction the sun shines.
const SUN: Vec3 = Vec3::new(-0.6, -1.0, -0.4);

fn main() -> anyhow::Result<()> {
    let mut scene = Scene::new(Camera::new(
        Vec3::new(0.0, 0.0, 3.0),
        Vec3::ZERO,
        60f32.to_radians(),
    ));
    scene.add_light(Light::directional(SUN, Rgb::WHITE, 0.9));
    scene.add_light(Light::point(
        Vec3::new(2.0, 2.0, 2.0),
        8.0,
        Rgb::new(250, 179, 135),
        2.0,
    ));
    scene.add_object(Object::new(Mesh::cube(), Material::DEFAULT, Mat4::IDENTITY));

    let shadow = ShadowMap::new(SHADOW_SIZE, Vec3::ZERO, 4.0, SUN);

    let mut framebuffer = Framebuffer::new(
        CELLS.0 as usize * PIXEL_SCALE,
        CELLS.1 as usize * PIXEL_SCALE,
    );
    let mut gpu = GpuRenderer::new(
        framebuffer.width() as u32,
        framebuffer.height() as u32,
        SHADOW_SIZE as u32,
    )?;
    println!("adapter: {}", gpu.adapter_info().name);

    // Cell aspect 0.5, matching a typical terminal.
    let aspect = framebuffer.width() as f32 * 0.5 / framebuffer.height() as f32;
    gpu.render(&scene, &shadow, aspect, &mut framebuffer)?;

    // Compare the GPU result with the CPU reference on the same scene.
    let mut cpu = Framebuffer::new(framebuffer.width(), framebuffer.height());
    scene.draw(&mut cpu, aspect, Some(&shadow));
    let within = framebuffer
        .color()
        .iter()
        .zip(cpu.color())
        .filter(|(gpu, cpu)| {
            let diff = |a: u8, b: u8| (i16::from(a) - i16::from(b)).unsigned_abs();
            diff(gpu.r, cpu.r) <= 16 && diff(gpu.g, cpu.g) <= 16 && diff(gpu.b, cpu.b) <= 16
        })
        .count();
    println!(
        "parity: {:.1}% of pixels within 16 levels of the CPU reference",
        100.0 * within as f32 / framebuffer.color().len() as f32
    );

    // ASCII parity: the GPU compute pass against the CPU mapper on identical
    // pixels. Only coverage mode exists on the GPU.
    let mut coverage = AsciiMapper::default();
    coverage.set_mode(GlyphMode::Coverage);
    let mut gpu_cells = CellBuffer::new(CELLS.0, CELLS.1);
    // The readback lags one frame by design, so run the pass twice: the second
    // call decodes the first frame's cells.
    for _ in 0..2 {
        gpu.render_cells(
            &scene,
            &shadow,
            aspect,
            (framebuffer.width() as u32, framebuffer.height() as u32),
            &coverage,
            &mut gpu_cells,
        )?;
    }
    let mut cpu_cells = CellBuffer::new(CELLS.0, CELLS.1);
    coverage.map(&framebuffer, &mut cpu_cells);
    let matching = gpu_cells
        .cells()
        .iter()
        .zip(cpu_cells.cells())
        .filter(|(gpu_cell, cpu_cell)| gpu_cell.ch == cpu_cell.ch)
        .count();
    println!(
        "cell parity: {:.1}% of cells share the CPU glyph",
        100.0 * matching as f32 / gpu_cells.cells().len() as f32
    );

    let mut cells = CellBuffer::new(CELLS.0, CELLS.1);
    AsciiMapper::default().map(&framebuffer, &mut cells);
    for y in 0..CELLS.1 {
        let row: String = (0..CELLS.0).map(|x| cells.get(x, y).unwrap().ch).collect();
        println!("{row}");
    }
    Ok(())
}
