//! GPU device management and the GPU rendering path.

pub mod renderer;

pub use renderer::GpuRenderer;

use anyhow::{Context, Result};
use wgpu::util::DeviceExt;

/// The WGSL module produced from the Rust shader crate at build time.
const SMOKE_WGSL: &str = include_str!(env!("SHADER_WGSL_PATH"));

/// Workgroup size declared by the `square` shader.
const SQUARE_WORKGROUP_SIZE: u32 = 64;

/// A headless wgpu device with its queue and adapter description.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
}

impl GpuContext {
    /// Creates a device from the default adapter, honoring wgpu's environment
    /// variables (`WGPU_ADAPTER_NAME`, `WGPU_BACKEND`, ...).
    pub fn new_headless() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(wgpu::util::initialize_adapter_from_env_or_default(
            &instance, None,
        ))
        .context("no compatible GPU adapter found")?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("glyghreal device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            default_queue: wgpu::QueueDescriptor {
                label: Some("glyghreal queue"),
            },
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: Default::default(),
        }))
        .context("failed to create GPU device")?;
        Ok(Self {
            device,
            queue,
            info,
        })
    }

    /// M0 smoke test: squares `values` on the GPU with the Rust `square` shader.
    pub fn smoke_square(&self, values: &[u32]) -> Result<Vec<u32>> {
        if values.is_empty() {
            return Ok(Vec::new());
        }

        let byte_len = std::mem::size_of_val(values) as u64;
        let input = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("smoke input"),
                contents: bytemuck::cast_slice(values),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smoke output"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smoke readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("smoke shader"),
                source: wgpu::ShaderSource::Wgsl(SMOKE_WGSL.into()),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("smoke pipeline"),
                layout: None,
                module: &module,
                entry_point: Some("square"),
                compilation_options: Default::default(),
                cache: None,
            });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smoke bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("smoke encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("smoke pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let workgroups = (values.len() as u32).div_ceil(SQUARE_WORKGROUP_SIZE);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, byte_len);
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("GPU poll failed")?;
        receiver
            .recv()
            .context("map callback was dropped")?
            .context("buffer map failed")?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|error| anyhow::anyhow!("buffer map range failed: {error:?}"))?;
        let squared: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        readback.unmap();
        Ok(squared)
    }
}
