//! GPU rendering path: a shadow pass and a lit geometry pass driven by the
//! Rust shaders, read back into a CPU framebuffer for the ASCII stage.

use anyhow::{Context, Result};
use bytemuck::Zeroable;
use glyghreal_render::ascii::{AsciiMapper, DITHER_AMPLITUDE};
use glyghreal_render::dither::DitherMode;
use glyghreal_render::math::{UVec4, Vec4};
use glyghreal_render::raster::Framebuffer;
use glyghreal_render::{Light, LightKind, Scene, ShadowMap};
use glyghreal_shaders::{
    AsciiParams, GpuCell, GpuGlyph, GpuInstance, GpuLight, GpuVertex, Uniforms,
};
use glyghreal_terminal::{CellBuffer, ColorDepth, Rgb, palette};
use wgpu::util::DeviceExt;

use crate::GpuContext;

/// The SPIR-V module produced from the Rust shader crate at build time.
const SHADERS_SPV: &[u8] = include_bytes!(env!("SHADER_SPV_PATH"));

/// Color target format of the main pass.
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Shadow map format: one float depth per texel.
const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// Depth format used by both passes.
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Largest number of lights one frame can submit.
pub const MAX_LIGHTS: usize = 8;
/// Threads per axis of the ASCII compute workgroup.
const ASCII_WORKGROUP: u32 = 8;

/// One object draw call into the shared vertex and index buffers.
#[derive(Copy, Clone, Debug)]
struct Draw {
    index_start: u32,
    index_count: u32,
    base_vertex: i32,
    instance: u32,
}

/// Buffers that only change when the ASCII settings change.
struct AsciiResources {
    glyphs: wgpu::Buffer,
    dither: wgpu::Buffer,
    palette: wgpu::Buffer,
    key: AsciiKey,
}

/// Identity of the ASCII settings a cached buffer set was built for.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct AsciiKey {
    dither: DitherMode,
    depth: ColorDepth,
    glyphs: usize,
}

/// Persistent, double-buffered cell readback.
///
/// The ASCII pass writes one buffer pair while the CPU decodes the previous
/// frame's, so the CPU never waits for the GPU to finish the current frame.
struct CellReadback {
    storage: [wgpu::Buffer; 2],
    staging: [wgpu::Buffer; 2],
    capacity: u64,
    /// Pair used by the next submission.
    next: usize,
    /// Map in flight for the pair submitted last frame.
    pending: Option<PendingCells>,
}

/// A staging buffer waiting to be decoded.
struct PendingCells {
    index: usize,
    receiver: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    width: u16,
    height: u16,
}

impl CellReadback {
    /// Smallest buffer size; grows with the cell grid.
    const INITIAL_CAPACITY: u64 = 1024;

    fn new(device: &wgpu::Device) -> Self {
        Self {
            storage: [
                create_buffer(
                    device,
                    "cells 0",
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    Self::INITIAL_CAPACITY,
                ),
                create_buffer(
                    device,
                    "cells 1",
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    Self::INITIAL_CAPACITY,
                ),
            ],
            staging: [
                create_buffer(
                    device,
                    "cells readback 0",
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    Self::INITIAL_CAPACITY,
                ),
                create_buffer(
                    device,
                    "cells readback 1",
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    Self::INITIAL_CAPACITY,
                ),
            ],
            capacity: Self::INITIAL_CAPACITY,
            next: 0,
            pending: None,
        }
    }

    /// Grows both buffer pairs when the cell grid needs more room.
    fn ensure_capacity(&mut self, device: &wgpu::Device, byte_len: u64) {
        if byte_len <= self.capacity {
            return;
        }
        if let Some(pending) = self.pending.take() {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            self.staging[pending.index].unmap();
        }
        self.capacity = byte_len.next_power_of_two();
        for index in 0..2 {
            self.storage[index] = create_buffer(
                device,
                "cells",
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                self.capacity,
            );
            self.staging[index] = create_buffer(
                device,
                "cells readback",
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                self.capacity,
            );
        }
    }
}

/// Creates a buffer with the given usage and size.
fn create_buffer(
    device: &wgpu::Device,
    label: &str,
    usage: wgpu::BufferUsages,
    size: u64,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// Offscreen targets and the readback buffer, replaced on resize.
struct Targets {
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    shadow_color_view: wgpu::TextureView,
    shadow_depth_view: wgpu::TextureView,
    readback: wgpu::Buffer,
    padded_bytes_per_row: u32,
}

/// The GPU rendering path.
///
/// Owns the pipelines and offscreen targets. [`GpuRenderer::render`] uploads
/// the current scene, draws it, and copies the color target into a
/// [`Framebuffer`].
pub struct GpuRenderer {
    context: GpuContext,
    width: u32,
    height: u32,
    shadow_size: u32,
    bind_group_layout: wgpu::BindGroupLayout,
    shadow_bind_group_layout: wgpu::BindGroupLayout,
    ascii_bind_group_layout: wgpu::BindGroupLayout,
    mesh_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    ascii_pipeline: wgpu::ComputePipeline,
    /// Cached glyph, dither and palette buffers.
    ascii: Option<AsciiResources>,
    /// Double-buffered cell output.
    cells: CellReadback,
    targets: Targets,
}

impl GpuRenderer {
    /// Creates a renderer for a `width` x `height` pixel target.
    pub fn new(width: u32, height: u32, shadow_size: u32) -> Result<Self> {
        let context = GpuContext::new_headless()?;
        let device = &context.device;

        let module = {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("glyghreal shaders"),
                source: wgpu::util::make_spirv(SHADERS_SPV),
            });
            match pollster::block_on(scope.pop()) {
                Some(error) => {
                    let info = pollster::block_on(module.get_compilation_info());
                    let details: Vec<&str> = info
                        .messages
                        .iter()
                        .map(|message| message.message.as_str())
                        .collect();
                    anyhow::bail!("shader module rejected: {error}\n{}", details.join("\n"))
                }
                None => module,
            }
        };

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene layout"),
            entries: &[
                storage_entry(0, wgpu::ShaderStages::VERTEX),
                storage_entry(1, wgpu::ShaderStages::VERTEX),
                storage_entry(2, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_entry(4, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        // The shadow pass cannot bind the texture it renders into, so it gets
        // a narrower layout with only the geometry and uniform bindings.
        let shadow_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shadow layout"),
                entries: &[
                    storage_entry(0, wgpu::ShaderStages::VERTEX),
                    storage_entry(1, wgpu::ShaderStages::VERTEX),
                    storage_entry(2, wgpu::ShaderStages::VERTEX),
                ],
            });
        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow layout"),
                bind_group_layouts: &[Some(&shadow_bind_group_layout)],
                immediate_size: 0,
            });

        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("mesh_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: primitive_state(),
            depth_stencil: Some(depth_state()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("mesh_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow pipeline"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("shadow_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: primitive_state(),
            depth_stencil: Some(depth_state()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("shadow_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: SHADOW_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let ascii_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ascii layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    storage_entry(2, wgpu::ShaderStages::COMPUTE),
                    storage_entry(3, wgpu::ShaderStages::COMPUTE),
                    storage_entry(4, wgpu::ShaderStages::COMPUTE),
                    storage_entry(5, wgpu::ShaderStages::COMPUTE),
                ],
            });
        let ascii_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ascii layout"),
                bind_group_layouts: &[Some(&ascii_bind_group_layout)],
                immediate_size: 0,
            });
        let ascii_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ascii pipeline"),
            layout: Some(&ascii_pipeline_layout),
            module: &module,
            entry_point: Some("ascii_cs"),
            compilation_options: Default::default(),
            cache: None,
        });

        let targets = create_targets(device, width, height, shadow_size);
        let cells = CellReadback::new(device);
        Ok(Self {
            context,
            width,
            height,
            shadow_size,
            bind_group_layout,
            shadow_bind_group_layout,
            ascii_bind_group_layout,
            mesh_pipeline,
            shadow_pipeline,
            ascii_pipeline,
            ascii: None,
            cells,
            targets,
        })
    }

    /// Description of the adapter running the pipeline.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.context.info
    }

    /// Resizes the offscreen targets.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == self.width && height == self.height {
            return;
        }
        self.width = width;
        self.height = height;
        self.targets = create_targets(&self.context.device, width, height, self.shadow_size);
    }

    /// Draws `scene` on the GPU and copies the result into `framebuffer`.
    ///
    /// `aspect` is the display aspect ratio; `shadow` provides the sun's
    /// view-projection for the shadow pass.
    pub fn render(
        &mut self,
        scene: &Scene,
        shadow: &ShadowMap,
        aspect: f32,
        framebuffer: &mut Framebuffer,
    ) -> Result<()> {
        self.resize(framebuffer.width() as u32, framebuffer.height() as u32);
        if self.width == 0 || self.height == 0 {
            return Ok(());
        }
        if scene.objects.is_empty() {
            framebuffer.clear(Rgb::BLACK);
            return Ok(());
        }

        self.draw_scene(scene, shadow, aspect)?;
        self.read_back_framebuffer(framebuffer)
    }

    /// Renders the scene and maps it to cells on the GPU.
    ///
    /// `pixels` is the size of the color target. The cells written are one
    /// frame behind: this call decodes the previous frame's GPU result and
    /// submits the current one, so the CPU never waits for the GPU. Only
    /// coverage glyph mode is handled here; callers fall back to
    /// [`GpuRenderer::render`] plus the CPU mapper for the ramp or
    /// Floyd-Steinberg dithering.
    pub fn render_cells(
        &mut self,
        scene: &Scene,
        shadow: &ShadowMap,
        aspect: f32,
        pixels: (u32, u32),
        mapper: &AsciiMapper,
        cells: &mut CellBuffer,
    ) -> Result<()> {
        self.resize(pixels.0, pixels.1);
        if self.width == 0 || self.height == 0 || cells.width() == 0 || cells.height() == 0 {
            return Ok(());
        }
        if scene.objects.is_empty() {
            cells.clear();
            return Ok(());
        }

        // Decode the previous frame first: its GPU work finished long ago, so
        // the wait is short.
        self.read_previous_cells(cells)?;

        self.draw_scene(scene, shadow, aspect)?;
        self.submit_cells(mapper, cells)
    }

    /// Encodes and submits the shadow and main passes, then queues the color
    /// readback copy.
    fn draw_scene(&mut self, scene: &Scene, shadow: &ShadowMap, aspect: f32) -> Result<()> {
        let (vertices, indices, instances, draws) = collect_scene(scene);

        let device = &self.context.device;
        let queue = &self.context.queue;
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("instances"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let gpu_lights: Vec<GpuLight> = scene
            .lights
            .iter()
            .take(MAX_LIGHTS)
            .map(to_gpu_light)
            .collect();
        let dummy_lights = [GpuLight::zeroed()];
        let lights_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lights"),
            contents: bytemuck::cast_slice(if gpu_lights.is_empty() {
                &dummy_lights
            } else {
                gpu_lights.as_slice()
            }),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let uniforms = Uniforms {
            camera_view_projection: scene.camera.view_projection(aspect),
            light_view_projection: shadow.view_projection(),
            eye: scene.camera.position.extend(1.0),
            shadow_size: self.shadow_size,
            light_count: gpu_lights.len() as u32,
            _pad: [0; 2],
        };
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instance_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.targets.shadow_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: lights_buffer.as_entire_binding(),
                },
            ],
        });
        let shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow scene"),
            layout: &self.shadow_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instance_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("glyghreal frame"),
        });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.shadow_color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        // Depth 1.0 means "nothing here", so empty texels are lit.
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 1.0,
                            g: 0.0,
                            b: 0.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.shadow_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &shadow_bind_group, &[]);
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            for draw in &draws {
                pass.draw_indexed(
                    draw.index_start..draw.index_start + draw.index_count,
                    draw.base_vertex,
                    draw.instance..draw.instance + 1,
                );
            }
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.mesh_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            for draw in &draws {
                pass.draw_indexed(
                    draw.index_start..draw.index_start + draw.index_count,
                    draw.base_vertex,
                    draw.instance..draw.instance + 1,
                );
            }
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.targets.color,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.targets.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.targets.padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }

    /// Waits for the color readback and copies it into `framebuffer`.
    fn read_back_framebuffer(&mut self, framebuffer: &mut Framebuffer) -> Result<()> {
        let slice = self.targets.readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.context
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("GPU poll failed")?;
        receiver
            .recv()
            .context("map callback was dropped")?
            .context("buffer map failed")?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|error| anyhow::anyhow!("buffer map range failed: {error:?}"))?;
        let row_bytes = self.width as usize * 4;
        let colors = framebuffer.color_mut();
        for (y, row) in mapped
            .chunks(self.targets.padded_bytes_per_row as usize)
            .take(self.height as usize)
            .enumerate()
        {
            for (x, pixel) in row[..row_bytes].as_chunks::<4>().0.iter().enumerate() {
                colors[y * self.width as usize + x] = Rgb::new(pixel[0], pixel[1], pixel[2]);
            }
        }
        drop(mapped);
        self.targets.readback.unmap();
        Ok(())
    }

    /// Runs the ASCII compute pass and decodes the packed cells.
    /// Decodes the cells submitted on the previous frame, if any.
    ///
    /// Runs before the next submission so the wait only covers work that had
    /// a whole frame to finish.
    fn read_previous_cells(&mut self, cells: &mut CellBuffer) -> Result<()> {
        let Some(pending) = self.cells.pending.take() else {
            cells.clear();
            return Ok(());
        };
        if pending.width != cells.width() || pending.height != cells.height() {
            // The terminal was resized, the old frame no longer fits.
            let _ = self
                .context
                .device
                .poll(wgpu::PollType::wait_indefinitely());
            self.cells.staging[pending.index].unmap();
            cells.clear();
            return Ok(());
        }

        self.context
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("GPU poll failed")?;
        pending
            .receiver
            .recv()
            .context("map callback was dropped")?
            .context("cell buffer map failed")?;

        let slice = self.cells.staging[pending.index].slice(..);
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| anyhow::anyhow!("cell map range failed: {error:?}"))?;
        let width = cells.width() as usize;
        for (index, chunk) in mapped.as_chunks::<8>().0.iter().enumerate() {
            let glyph = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let color = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            cells.put(
                (index % width) as u16,
                (index / width) as u16,
                char::from_u32(glyph).unwrap_or('?'),
                Rgb::new((color >> 16) as u8, (color >> 8) as u8, color as u8),
                Rgb::BLACK,
            );
        }
        drop(mapped);
        self.cells.staging[pending.index].unmap();
        Ok(())
    }

    /// Runs the ASCII compute pass and queues its readback for the next frame.
    fn submit_cells(&mut self, mapper: &AsciiMapper, cells: &CellBuffer) -> Result<()> {
        let device = &self.context.device;
        let queue = &self.context.queue;

        let key = AsciiKey {
            dither: mapper.dither(),
            depth: mapper.color_depth(),
            glyphs: mapper.glyphs().len(),
        };
        if self.ascii.as_ref().map(|resources| resources.key) != Some(key) {
            self.ascii = Some(create_ascii_resources(device, mapper, key));
        }
        let resources = self.ascii.as_ref().expect("resources were just created");
        let palette_len = palette(mapper.color_depth()).len() as u32;

        let params = AsciiParams {
            sizes: UVec4::new(
                cells.width() as u32,
                cells.height() as u32,
                self.width,
                self.height,
            ),
            options: UVec4::new(
                dither_mode_code(mapper.dither()),
                key.glyphs as u32,
                u32::from(palette_len > 0),
                palette_len,
            ),
            tuning: Vec4::new(DITHER_AMPLITUDE, 0.0, 0.0, 0.0),
        };
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ascii params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let cell_count = cells.width() as usize * cells.height() as usize;
        let byte_len = (cell_count * std::mem::size_of::<GpuCell>()) as u64;
        self.cells.ensure_capacity(device, byte_len);
        let index = self.cells.next;

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ascii"),
            layout: &self.ascii_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.targets.color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.cells.storage[index].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: resources.glyphs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: resources.dither.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: resources.palette.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ascii pass"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ascii"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.ascii_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(
                (cells.width() as u32).div_ceil(ASCII_WORKGROUP),
                (cells.height() as u32).div_ceil(ASCII_WORKGROUP),
                1,
            );
        }
        encoder.copy_buffer_to_buffer(
            &self.cells.storage[index],
            0,
            &self.cells.staging[index],
            0,
            byte_len,
        );
        queue.submit(std::iter::once(encoder.finish()));

        let (sender, receiver) = std::sync::mpsc::channel();
        {
            let slice = self.cells.staging[index].slice(..);
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        }
        self.cells.pending = Some(PendingCells {
            index,
            receiver,
            width: cells.width(),
            height: cells.height(),
        });
        self.cells.next ^= 1;
        Ok(())
    }
}

fn storage_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Numeric dither mode understood by the ASCII shader.
fn dither_mode_code(mode: DitherMode) -> u32 {
    match mode {
        DitherMode::Bayer => 1,
        DitherMode::BlueNoise => 2,
        DitherMode::None | DitherMode::FloydSteinberg => 0,
    }
}

/// Builds the static buffers that back the ASCII compute pass.
fn create_ascii_resources(
    device: &wgpu::Device,
    mapper: &AsciiMapper,
    key: AsciiKey,
) -> AsciiResources {
    let gpu_glyphs: Vec<GpuGlyph> = mapper
        .glyphs()
        .entries()
        .iter()
        .map(|entry| GpuGlyph {
            ch: entry.ch as u32,
            ink: entry.ink,
            coverage: entry.coverage,
        })
        .collect();
    let glyphs = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glyphs"),
        contents: bytemuck::cast_slice(&gpu_glyphs),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let thresholds = mapper
        .threshold_map()
        .map(|map| *map.values())
        .unwrap_or([0.0; 64]);
    let dither = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dither"),
        contents: bytemuck::cast_slice(&thresholds),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let colors: Vec<Vec4> = palette(mapper.color_depth())
        .iter()
        .map(|color| {
            Vec4::new(
                color.r as f32 / 255.0,
                color.g as f32 / 255.0,
                color.b as f32 / 255.0,
                1.0,
            )
        })
        .collect();
    let dummy = [Vec4::ZERO];
    let palette = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("palette"),
        contents: bytemuck::cast_slice(if colors.is_empty() {
            &dummy
        } else {
            colors.as_slice()
        }),
        usage: wgpu::BufferUsages::STORAGE,
    });

    AsciiResources {
        glyphs,
        dither,
        palette,
        key,
    }
}

fn primitive_state() -> wgpu::PrimitiveState {
    wgpu::PrimitiveState {
        topology: wgpu::PrimitiveTopology::TriangleList,
        strip_index_format: None,
        front_face: wgpu::FrontFace::Ccw,
        cull_mode: None,
        unclipped_depth: false,
        polygon_mode: wgpu::PolygonMode::Fill,
        conservative: false,
    }
}

fn depth_state() -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::Less),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

/// Builds the color, depth, shadow and readback targets.
fn create_targets(device: &wgpu::Device, width: u32, height: u32, shadow_size: u32) -> Targets {
    let width = width.max(1);
    let height = height.max(1);
    let shadow_size = shadow_size.max(1);

    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("color target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());

    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("main depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());

    let shadow_color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shadow map"),
        size: wgpu::Extent3d {
            width: shadow_size,
            height: shadow_size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SHADOW_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let shadow_color_view = shadow_color.create_view(&wgpu::TextureViewDescriptor::default());

    let shadow_depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shadow depth"),
        size: wgpu::Extent3d {
            width: shadow_size,
            height: shadow_size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let shadow_depth_view = shadow_depth.create_view(&wgpu::TextureViewDescriptor::default());

    let padded_bytes_per_row = ((width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: u64::from(padded_bytes_per_row) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    Targets {
        color,
        color_view,
        depth_view,
        shadow_color_view,
        shadow_depth_view,
        readback,
        padded_bytes_per_row,
    }
}

/// Flattens the scene into buffers for one upload.
fn collect_scene(scene: &Scene) -> (Vec<GpuVertex>, Vec<u32>, Vec<GpuInstance>, Vec<Draw>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut instances = Vec::new();
    let mut draws = Vec::new();

    for object in &scene.objects {
        let base_vertex = vertices.len() as i32;
        let index_start = indices.len() as u32;

        vertices.extend(object.mesh.vertices.iter().map(|vertex| GpuVertex {
            position: vertex.position.extend(1.0),
            normal: vertex.normal.extend(0.0),
            color: Vec4::new(
                vertex.color.r as f32 / 255.0,
                vertex.color.g as f32 / 255.0,
                vertex.color.b as f32 / 255.0,
                1.0,
            ),
        }));
        indices.extend_from_slice(&object.mesh.indices);
        instances.push(GpuInstance {
            model: object.transform,
            normal_matrix: object.transform.inverse().transpose(),
            color: Vec4::ONE,
            surface: Vec4::new(
                object.material.roughness,
                object.material.metallic,
                0.0,
                0.0,
            ),
        });
        draws.push(Draw {
            index_start,
            index_count: object.mesh.indices.len() as u32,
            base_vertex,
            instance: instances.len() as u32 - 1,
        });
    }

    (vertices, indices, instances, draws)
}

/// Converts a CPU light into its GPU representation.
fn to_gpu_light(light: &Light) -> GpuLight {
    let (position, kind, range) = match light.kind {
        LightKind::Directional { direction } => (direction, 0.0, 0.0),
        LightKind::Point { position, range } => (position, 1.0, range),
    };
    GpuLight {
        position: position.extend(0.0),
        color: Vec4::new(
            light.color.r as f32 / 255.0,
            light.color.g as f32 / 255.0,
            light.color.b as f32 / 255.0,
            light.intensity,
        ),
        params: Vec4::new(kind, range, 0.0, 0.0),
    }
}
