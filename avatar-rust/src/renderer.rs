use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use wgpu::util::DeviceExt;

use crate::cloth::Vertex;
use crate::vrm::{KeytarMode, MaterialDef, TextureData, VrmAvatar};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    key_light_dir: [f32; 4],
    rim_light_dir: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniform {
    base_color: [f32; 4],
    shade_color: [f32; 4],
    rim_color: [f32; 4],
    emissive_color: [f32; 4],
    params0: [f32; 4],
    params1: [f32; 4],
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    mat_idx: usize,
    alpha_mode: u32,
}

struct CoreResources {
    cam_buf: wgpu::Buffer,
    cam_bg: wgpu::BindGroup,
    mat_bgs: Vec<wgpu::BindGroup>,
    pipe_opaque: wgpu::RenderPipeline,
    pipe_blend: wgpu::RenderPipeline,
    avatar_meshes: Vec<GpuMesh>,
    keytar_meshes: Vec<(GpuMesh, bool)>,
    acc_meshes: Vec<GpuMesh>,
    premultiply_alpha: bool,
}

struct OffscreenTargets {
    resolve_tex: wgpu::Texture,
    readback_buf: wgpu::Buffer,
    padded_bpr: u32,
}

struct WindowedState {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    alpha_mode_name: String,
    egui_renderer: egui_wgpu::Renderer,
}

pub struct WgpuRenderer {
    pub adapter_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    core: CoreResources,
    msaa_tex: wgpu::Texture,
    depth_tex: wgpu::Texture,
    offscreen: Option<OffscreenTargets>,
    windowed: Option<WindowedState>,
    width: u32,
    height: u32,
}

impl WgpuRenderer {
    pub fn new(avatar: &VrmAvatar, width: u32, height: u32) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .context("No Vulkan/GPU adapter found")?;

        let adapter_name = adapter.get_info().name;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("IrohaWgpuDevice"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))?;

        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let core = Self::init_core(&device, &queue, avatar, format, false);
        let (msaa_tex, resolve_tex, depth_tex, readback_buf, padded_bpr) =
            Self::create_offscreen_targets(&device, format, width, height);

        Ok(Self {
            adapter_name,
            device,
            queue,
            core,
            msaa_tex,
            depth_tex,
            offscreen: Some(OffscreenTargets {
                resolve_tex,
                readback_buf,
                padded_bpr,
            }),
            windowed: None,
            width,
            height,
        })
    }

    pub fn new_windowed(
        avatar: &mut VrmAvatar,
        raw_display: RawDisplayHandle,
        raw_window: RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let surface = unsafe {
            instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: raw_display,
                raw_window_handle: raw_window,
            })
        }
        .context("Failed to create wgpu Wayland surface")?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .context("No Vulkan/GPU adapter compatible with Wayland surface")?;

        let adapter_name = adapter.get_info().name;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("IrohaWgpuWindowDevice"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
            },
            None,
        ))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| *f == wgpu::TextureFormat::Bgra8UnormSrgb || *f == wgpu::TextureFormat::Rgba8UnormSrgb)
            .unwrap_or(caps.formats[0]);

        let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::PreMultiplied) {
            wgpu::CompositeAlphaMode::PreMultiplied
        } else if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::PostMultiplied) {
            wgpu::CompositeAlphaMode::PostMultiplied
        } else {
            caps.alpha_modes[0]
        };
        let premultiply_alpha = alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied;

        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes[0]
        };

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let core = Self::init_core(&device, &queue, avatar, format, premultiply_alpha);
        avatar.release_cpu_textures();

        let (msaa_tex, depth_tex) = Self::create_msaa_depth(&device, format, width.max(1), height.max(1));
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        Ok(Self {
            adapter_name,
            device,
            queue,
            core,
            msaa_tex,
            depth_tex,
            offscreen: None,
            windowed: Some(WindowedState {
                surface,
                config,
                alpha_mode_name: format!("{alpha_mode:?}"),
                egui_renderer,
            }),
            width: width.max(1),
            height: height.max(1),
        })
    }

    pub fn alpha_mode_name(&self) -> &str {
        self.windowed
            .as_ref()
            .map(|w| w.alpha_mode_name.as_str())
            .unwrap_or("Offscreen")
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if w == self.width && h == self.height {
            return;
        }
        self.width = w;
        self.height = h;
        if let Some(win) = &mut self.windowed {
            win.config.width = w;
            win.config.height = h;
            win.surface.configure(&self.device, &win.config);
            let (msaa, depth) = Self::create_msaa_depth(&self.device, win.config.format, w, h);
            self.msaa_tex = msaa;
            self.depth_tex = depth;
        }
    }

    fn init_core(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        avatar: &VrmAvatar,
        color_format: wgpu::TextureFormat,
        premultiply_alpha: bool,
    ) -> CoreResources {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("MToonShader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/mtoon.wgsl").into()),
        });

        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CamBGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MatBGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MToonPipeLayout"),
            bind_group_layouts: &[&cam_bgl, &mat_bgl],
            push_constant_ranges: &[],
        });

        let vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        };

        let make_pipeline = |blend: Option<wgpu::BlendState>, depth_write: bool, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipe_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: std::slice::from_ref(&vbuf_layout),
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth24Plus,
                    depth_write_enabled: depth_write,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: 4,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
                cache: None,
            })
        };

        let pipe_opaque = make_pipeline(None, true, "PipeOpaque");
        let blend_state = if premultiply_alpha {
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
        } else {
            wgpu::BlendState::ALPHA_BLENDING
        };
        let pipe_blend = make_pipeline(Some(blend_state), false, "PipeBlend");

        let cam_init = CameraUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            cam_pos: [0.0, 0.91, 2.96, if premultiply_alpha { 2.0 } else { 1.0 }],
            key_light_dir: [0.45, 0.55, 0.70, 0.0],
            rim_light_dir: [-0.45, 0.50, -0.74, 0.0],
        };
        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("CamBuf"),
            contents: bytemuck::bytes_of(&cam_init),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CamBG"),
            layout: &cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_buf.as_entire_binding(),
            }],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("LinearSampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let white_tex = Self::upload_texture(
            device,
            queue,
            &TextureData {
                width: 1,
                height: 1,
                rgba: vec![255, 255, 255, 255],
            },
        );
        let tex_views: Vec<wgpu::TextureView> = avatar
            .textures
            .iter()
            .map(|t| Self::upload_texture(device, queue, t))
            .collect();

        let mat_bgs: Vec<wgpu::BindGroup> = avatar
            .materials
            .iter()
            .map(|m| Self::create_mat_bg(device, &mat_bgl, m, &tex_views, &white_tex, &sampler))
            .collect();

        let avatar_meshes = avatar
            .primitives
            .iter()
            .map(|p| {
                Self::create_gpu_mesh(
                    device,
                    &p.dyn_verts,
                    &p.indices,
                    p.material_idx,
                    avatar.materials[p.material_idx].alpha_mode,
                )
            })
            .collect();

        let keytar_meshes = avatar
            .keytar_prims
            .iter()
            .map(|p| {
                (
                    Self::create_gpu_mesh(
                        device,
                        &p.dyn_verts,
                        &p.indices,
                        p.material_idx,
                        avatar.materials[p.material_idx].alpha_mode,
                    ),
                    p.is_strap,
                )
            })
            .collect();

        let acc_meshes = avatar
            .acc_prims
            .iter()
            .map(|p| {
                Self::create_gpu_mesh(
                    device,
                    &p.dyn_verts,
                    &p.indices,
                    p.material_idx,
                    avatar.materials[p.material_idx].alpha_mode,
                )
            })
            .collect();

        CoreResources {
            cam_buf,
            cam_bg,
            mat_bgs,
            pipe_opaque,
            pipe_blend,
            avatar_meshes,
            keytar_meshes,
            acc_meshes,
            premultiply_alpha,
        }
    }

    fn upload_texture(device: &wgpu::Device, queue: &wgpu::Queue, td: &TextureData) -> wgpu::TextureView {
        let size = wgpu::Extent3d {
            width: td.width.max(1),
            height: td.height.max(1),
            depth_or_array_layers: 1,
        };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("VrmTex"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let data = if td.rgba.is_empty() {
            vec![255u8; (size.width * size.height * 4) as usize]
        } else {
            td.rgba.clone()
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.width * 4),
                rows_per_image: Some(size.height),
            },
            size,
        );
        tex.create_view(&Default::default())
    }

    fn create_mat_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        m: &MaterialDef,
        tex_views: &[wgpu::TextureView],
        white_tex: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        let u = MaterialUniform {
            base_color: m.base_color.to_array(),
            shade_color: m.shade_color.to_array(),
            rim_color: m.rim_color.to_array(),
            emissive_color: m.emissive_color.to_array(),
            params0: [m.shade_shift, m.shade_toony, m.rim_power, m.cutoff],
            params1: [
                if m.is_pbr { 1.0 } else { 0.0 },
                m.metallic,
                m.roughness,
                m.alpha_mode as f32,
            ],
        };
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("MatBuf"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let main_v = m.main_tex.and_then(|i| tex_views.get(i)).unwrap_or(white_tex);
        let shade_v = m.shade_tex.and_then(|i| tex_views.get(i)).unwrap_or(main_v);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MatBG"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(main_v),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(shade_v),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
    }

    fn create_gpu_mesh(
        device: &wgpu::Device,
        verts: &[Vertex],
        indices: &[u32],
        mat_idx: usize,
        alpha_mode: u32,
    ) -> GpuMesh {
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("DynVB"),
            contents: bytemuck::cast_slice(verts),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("IB"),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        GpuMesh {
            vb,
            ib,
            index_count: indices.len() as u32,
            mat_idx,
            alpha_mode,
        }
    }

    fn create_msaa_depth(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::Texture) {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("MsaaColor"),
            size,
            mip_level_count: 1,
            sample_count: 4,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("MsaaDepth"),
            size,
            mip_level_count: 1,
            sample_count: 4,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth24Plus,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        (msaa_tex, depth_tex)
    }

    fn create_offscreen_targets(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::Texture, wgpu::Texture, wgpu::Buffer, u32) {
        let (msaa_tex, depth_tex) = Self::create_msaa_depth(device, format, width, height);
        let resolve_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ResolveColor"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = ((unpadded + align - 1) / align) * align;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ReadbackBuf"),
            size: (padded_bpr * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        (msaa_tex, resolve_tex, depth_tex, readback_buf, padded_bpr)
    }

    pub fn view_proj_matrix(&self, cam_pos: Vec3, target: Vec3, fov_y_deg: f32) -> Mat4 {
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let proj = Mat4::perspective_rh(fov_y_deg.to_radians(), aspect, 0.05, 50.0);
        let view = Mat4::look_at_rh(cam_pos, target, Vec3::Y);
        proj * view
    }

    pub fn set_camera(&self, cam_pos: Vec3, target: Vec3, fov_y_deg: f32) {
        let vp = self.view_proj_matrix(cam_pos, target, fov_y_deg);
        let u = CameraUniform {
            view_proj: vp.to_cols_array_2d(),
            cam_pos: [
                cam_pos.x,
                cam_pos.y,
                cam_pos.z,
                if self.core.premultiply_alpha { 2.0 } else { 1.0 },
            ],
            key_light_dir: [0.42, 0.56, 0.71, 0.0],
            rim_light_dir: [-0.42, 0.45, -0.78, 0.0],
        };
        self.queue.write_buffer(&self.core.cam_buf, 0, bytemuck::bytes_of(&u));
    }

    fn upload_dynamic_vertices(&self, avatar: &VrmAvatar) {
        for (i, prim) in avatar.primitives.iter().enumerate() {
            if prim.visible {
                self.queue
                    .write_buffer(&self.core.avatar_meshes[i].vb, 0, bytemuck::cast_slice(&prim.dyn_verts));
            }
        }
        for (i, prop) in avatar.keytar_prims.iter().enumerate() {
            if avatar.keytar_mode != KeytarMode::Hidden
                && !(prop.is_strap && avatar.keytar_mode == KeytarMode::Back)
            {
                self.queue
                    .write_buffer(&self.core.keytar_meshes[i].0.vb, 0, bytemuck::cast_slice(&prop.dyn_verts));
            }
        }
        for (i, prop) in avatar.acc_prims.iter().enumerate() {
            self.queue
                .write_buffer(&self.core.acc_meshes[i].vb, 0, bytemuck::cast_slice(&prop.dyn_verts));
        }
    }

    fn record_avatar_pass(
        core: &CoreResources,
        enc: &mut wgpu::CommandEncoder,
        msaa_view: &wgpu::TextureView,
        resolve_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        avatar: &VrmAvatar,
        bg: Vec4,
    ) {
        let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("MainPass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: msaa_view,
                resolve_target: Some(resolve_view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: bg.x as f64,
                        g: bg.y as f64,
                        b: bg.z as f64,
                        a: bg.w as f64,
                    }),
                    store: wgpu::StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        rpass.set_pipeline(&core.pipe_opaque);
        rpass.set_bind_group(0, &core.cam_bg, &[]);
        for (i, gm) in core.avatar_meshes.iter().enumerate() {
            if avatar.primitives[i].visible && gm.alpha_mode != 2 {
                rpass.set_bind_group(1, &core.mat_bgs[gm.mat_idx], &[]);
                rpass.set_vertex_buffer(0, gm.vb.slice(..));
                rpass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..gm.index_count, 0, 0..1);
            }
        }
        if avatar.keytar_mode != KeytarMode::Hidden {
            for (gm, is_strap) in &core.keytar_meshes {
                if !(*is_strap && avatar.keytar_mode == KeytarMode::Back) && gm.alpha_mode != 2 {
                    rpass.set_bind_group(1, &core.mat_bgs[gm.mat_idx], &[]);
                    rpass.set_vertex_buffer(0, gm.vb.slice(..));
                    rpass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..gm.index_count, 0, 0..1);
                }
            }
        }
        for gm in &core.acc_meshes {
            if gm.alpha_mode != 2 {
                rpass.set_bind_group(1, &core.mat_bgs[gm.mat_idx], &[]);
                rpass.set_vertex_buffer(0, gm.vb.slice(..));
                rpass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..gm.index_count, 0, 0..1);
            }
        }

        rpass.set_pipeline(&core.pipe_blend);
        rpass.set_bind_group(0, &core.cam_bg, &[]);
        for (i, gm) in core.avatar_meshes.iter().enumerate() {
            if avatar.primitives[i].visible && gm.alpha_mode == 2 {
                rpass.set_bind_group(1, &core.mat_bgs[gm.mat_idx], &[]);
                rpass.set_vertex_buffer(0, gm.vb.slice(..));
                rpass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..gm.index_count, 0, 0..1);
            }
        }
    }

    pub fn render_rgba8(&self, avatar: &VrmAvatar, bg: Vec4) -> Vec<u8> {
        let off = self.offscreen.as_ref().expect("offscreen targets required");
        self.upload_dynamic_vertices(avatar);

        let msaa_view = self.msaa_tex.create_view(&Default::default());
        let resolve_view = off.resolve_tex.create_view(&Default::default());
        let depth_view = self.depth_tex.create_view(&Default::default());

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("RenderEnc"),
        });
        Self::record_avatar_pass(&self.core, &mut enc, &msaa_view, &resolve_view, &depth_view, avatar, bg);

        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &off.resolve_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &off.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(off.padded_bpr),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(std::iter::once(enc.finish()));
        let slice = off.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();

        let data = slice.get_mapped_range();
        let row_bytes = (self.width * 4) as usize;
        let mut out = Vec::with_capacity(row_bytes * self.height as usize);
        for y in 0..self.height as usize {
            let start = y * off.padded_bpr as usize;
            out.extend_from_slice(&data[start..start + row_bytes]);
        }
        drop(data);
        off.readback_buf.unmap();
        out
    }

    pub fn render_windowed(
        &mut self,
        avatar: &VrmAvatar,
        ui_ctx: &egui::Context,
        full_output: egui::FullOutput,
        draw_avatar: bool,
    ) -> Result<()> {
        if draw_avatar {
            self.upload_dynamic_vertices(avatar);
        }

        let win = self.windowed.as_mut().context("windowed state missing")?;
        let frame = match win.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                win.surface.configure(&self.device, &win.config);
                win.surface.get_current_texture()?
            }
            Err(wgpu::SurfaceError::Timeout) => return Ok(()),
            Err(e) => return Err(e.into()),
        };

        let surf_view = frame.texture.create_view(&Default::default());
        let msaa_view = self.msaa_tex.create_view(&Default::default());
        let depth_view = self.depth_tex.create_view(&Default::default());

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("DesktopEnc"),
        });

        if draw_avatar {
            Self::record_avatar_pass(&self.core, &mut enc, &msaa_view, &surf_view, &depth_view, avatar, Vec4::ZERO);
        } else {
            let _rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("TransparentClearPass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surf_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }

        // egui overlay pass
        let paint_jobs = ui_ctx.tessellate(full_output.shapes, 1.0);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.width, self.height],
            pixels_per_point: 1.0,
        };
        for (id, delta) in &full_output.textures_delta.set {
            win.egui_renderer.update_texture(&self.device, &self.queue, *id, delta);
        }
        win.egui_renderer
            .update_buffers(&self.device, &self.queue, &mut enc, &paint_jobs, &screen_desc);
        {
            let rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("EguiPass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surf_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut rpass_static = rpass.forget_lifetime();
            win.egui_renderer.render(&mut rpass_static, &paint_jobs, &screen_desc);
        }
        for id in &full_output.textures_delta.free {
            win.egui_renderer.free_texture(id);
        }

        self.queue.submit(std::iter::once(enc.finish()));
        frame.present();
        Ok(())
    }
}
