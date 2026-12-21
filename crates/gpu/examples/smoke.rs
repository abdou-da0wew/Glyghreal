//! M0 GPU smoke test: run the Rust `square` compute shader and check results.

use glyghreal_gpu::GpuContext;

fn main() -> anyhow::Result<()> {
    let gpu = GpuContext::new_headless()?;
    println!(
        "adapter: {} ({:?}, {:?})",
        gpu.info.name, gpu.info.backend, gpu.info.device_type
    );

    let values = [3u32, 4, 5, 6, 7];
    let squared = gpu.smoke_square(&values)?;
    println!("input:  {values:?}");
    println!("output: {squared:?}");

    let expected: Vec<u32> = values.iter().map(|value| value * value).collect();
    assert_eq!(
        squared, expected,
        "GPU result differs from the CPU reference"
    );
    println!("compute smoke test passed");
    Ok(())
}
