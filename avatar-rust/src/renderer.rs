use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use wgpu::util::DeviceExt;

use crate::obs_stream::{
    write_obs_packet, OBS_BONE_QUATS_DIM, OBS_IMG_SIZE, OBS_RGB_BYTES, OBS_SHM_PATH,
    OBS_TACTILE_DIM,
};
use crate::physics::{DebugVertex, StageUniform, MAX_DEBUG_VERTICES};
use crate::vrm::{GpuVertex, KeytarMode, MaterialDef, TextureData, VrmAvatar};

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
    params2: [f32; 4],
    params3: [f32; 4],
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    mat_idx: usize,
    alpha_mode: u32,
    outline_width: f32,
}

struct StudioStageResources {
    stage_buf: wgpu::Buffer,
    stage_bg: wgpu::BindGroup,
    cam_model_buf: wgpu::Buffer,
    cam_model_bg: wgpu::BindGroup,
    pipe_floor: wgpu::RenderPipeline,
    pipe_debug_depth: wgpu::RenderPipeline,
    pipe_debug_xray: wgpu::RenderPipeline,
    debug_depth_buf: wgpu::Buffer,
    debug_xray_buf: wgpu::Buffer,
}

struct CoreResources {
    cam_bgl: wgpu::BindGroupLayout,
    cam_buf: wgpu::Buffer,
    cam_bg: wgpu::BindGroup,
    skin_mats_buf: wgpu::Buffer,
    kt_shield_buf: wgpu::Buffer,
    skin_bg: wgpu::BindGroup,
    mat_bgs: Vec<wgpu::BindGroup>,
    pipe_opaque: wgpu::RenderPipeline,
    pipe_outline: wgpu::RenderPipeline,
    pipe_blend: wgpu::RenderPipeline,
    avatar_meshes: Vec<GpuMesh>,
    keytar_meshes: Vec<(GpuMesh, bool)>,
    acc_meshes: Vec<GpuMesh>,
    premultiply_alpha: bool,
    studio_stage: StudioStageResources,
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

struct ObsReadbackSlot {
    front_buf: wgpu::Buffer,
    side_buf: wgpu::Buffer,
    state: Arc<AtomicU8>, // 0 = Idle, 1 = Pending, 2 = Ready
    pending_maps: Arc<AtomicU8>,
    seq: u64,
    keytar_mode: u32,
    tactile: [f32; OBS_TACTILE_DIM],
    bone_quats: [f32; OBS_BONE_QUATS_DIM],
}

struct ObsCaptureResources {
    msaa_tex: wgpu::Texture,
    resolve_tex: wgpu::Texture,
    depth_tex: wgpu::Texture,
    cam_front_bg: wgpu::BindGroup,
    cam_side_bg: wgpu::BindGroup,
    padded_bpr: u32,
    slots: [ObsReadbackSlot; 2],
    next_seq: u64,
}

pub struct WgpuRenderer {
    pub adapter_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    core: CoreResources,
    core_format: wgpu::TextureFormat,
    msaa_tex: wgpu::Texture,
    depth_tex: wgpu::Texture,
    offscreen: Option<OffscreenTargets>,
    windowed: Option<WindowedState>,
    obs: ObsCaptureResources,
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
        let obs = Self::init_obs_resources(&device, &core, format);

        Ok(Self {
            adapter_name,
            device,
            queue,
            core,
            core_format: format,
            msaa_tex,
            depth_tex,
            offscreen: Some(OffscreenTargets {
                resolve_tex,
                readback_buf,
                padded_bpr,
            }),
            windowed: None,
            obs,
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
            desired_maximum_frame_latency: 1,
        };
        surface.configure(&device, &config);

        let core = Self::init_core(&device, &queue, avatar, format, premultiply_alpha);
        avatar.release_cpu_textures();

        let (msaa_tex, depth_tex) = Self::create_msaa_depth(&device, format, width.max(1), height.max(1));
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);
        let obs = Self::init_obs_resources(&device, &core, format);

        Ok(Self {
            adapter_name,
            device,
            queue,
            core,
            core_format: format,
            msaa_tex,
            depth_tex,
            offscreen: None,
            windowed: Some(WindowedState {
                surface,
                config,
                alpha_mode_name: format!("{alpha_mode:?}"),
                egui_renderer,
            }),
            obs,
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
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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

        let skin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SkinBGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MToonPipeLayout"),
            bind_group_layouts: &[&cam_bgl, &mat_bgl, &skin_bgl],
            push_constant_ranges: &[],
        });

        let vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as u64,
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
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Uint16x4,
                },
                wgpu::VertexAttribute {
                    offset: 40,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x4,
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
        let pipe_outline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("PipeOutline"),
            layout: Some(&pipe_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_outline"),
                buffers: std::slice::from_ref(&vbuf_layout),
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_outline"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Front),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24Plus,
                depth_write_enabled: true,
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
        });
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

        let id_mat = Mat4::IDENTITY.to_cols_array_2d();
        let skin_mats_bytes: &[u8] = if avatar.gpu_skin_mats.is_empty() {
            bytemuck::bytes_of(&id_mat)
        } else {
            bytemuck::cast_slice(&avatar.gpu_skin_mats)
        };
        let skin_mats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("SkinMatsBuf"),
            contents: skin_mats_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let kt_shield_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("KtShieldBuf"),
            contents: bytemuck::bytes_of(&avatar.gpu_kt_shield),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let skin_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SkinBG"),
            layout: &skin_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: skin_mats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: kt_shield_buf.as_entire_binding(),
                },
            ],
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
            .enumerate()
            .map(|(mi, m)| {
                let sk = avatar.mat_shield_kinds.get(mi).copied().unwrap_or(0.0);
                Self::create_mat_bg(device, &mat_bgl, m, sk, &tex_views, &white_tex, &sampler)
            })
            .collect();

        let avatar_meshes = avatar
            .primitives
            .iter()
            .map(|p| {
                let mat = &avatar.materials[p.material_idx];
                Self::create_gpu_mesh(
                    device,
                    &p.gpu_verts,
                    &p.indices,
                    p.material_idx,
                    mat.alpha_mode,
                    mat.outline_width,
                    p.is_dynamic_vb || p.has_morphs_static,
                )
            })
            .collect();

        let keytar_meshes = avatar
            .keytar_prims
            .iter()
            .map(|p| {
                let mat = &avatar.materials[p.material_idx];
                (
                    Self::create_gpu_mesh(
                        device,
                        &p.gpu_verts,
                        &p.indices,
                        p.material_idx,
                        mat.alpha_mode,
                        mat.outline_width,
                        p.is_strap,
                    ),
                    p.is_strap,
                )
            })
            .collect();

        let acc_meshes = avatar
            .acc_prims
            .iter()
            .map(|p| {
                let mat = &avatar.materials[p.material_idx];
                Self::create_gpu_mesh(
                    device,
                    &p.gpu_verts,
                    &p.indices,
                    p.material_idx,
                    mat.alpha_mode,
                    mat.outline_width,
                    false,
                )
            })
            .collect();

        let studio_stage = Self::init_studio_stage(device, &cam_bgl, color_format);

        CoreResources {
            cam_bgl,
            cam_buf,
            cam_bg,
            skin_mats_buf,
            kt_shield_buf,
            skin_bg,
            mat_bgs,
            pipe_opaque,
            pipe_outline,
            pipe_blend,
            avatar_meshes,
            keytar_meshes,
            acc_meshes,
            premultiply_alpha,
            studio_stage,
        }
    }

    fn init_studio_stage(
        device: &wgpu::Device,
        cam_bgl: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
    ) -> StudioStageResources {
        let stage_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("StudioStageShader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/studio_stage.wgsl").into()),
        });

        let stage_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("StageBGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let stage_init = StageUniform::default();
        let stage_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("StageUniformBuf"),
            contents: bytemuck::bytes_of(&stage_init),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let stage_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("StageBG"),
            layout: &stage_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: stage_buf.as_entire_binding(),
            }],
        });

        let floor_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("FloorPipeLayout"),
            bind_group_layouts: &[cam_bgl, &stage_bgl],
            push_constant_ranges: &[],
        });
        let pipe_floor = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("PipeStudioFloor"),
            layout: Some(&floor_layout),
            vertex: wgpu::VertexState {
                module: &stage_shader,
                entry_point: Some("vs_floor"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &stage_shader,
                entry_point: Some("fs_floor"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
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
                depth_write_enabled: true,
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
        });

        let debug_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("DebugLineLayout"),
            bind_group_layouts: &[cam_bgl],
            push_constant_ranges: &[],
        });
        let debug_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<DebugVertex>() as u64,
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
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };
        let make_debug_pipe = |label: &str, depth_compare: wgpu::CompareFunction| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&debug_layout),
                vertex: wgpu::VertexState {
                    module: &stage_shader,
                    entry_point: Some("vs_debug"),
                    buffers: std::slice::from_ref(&debug_vbuf_layout),
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &stage_shader,
                    entry_point: Some("fs_debug"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::LineList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth24Plus,
                    depth_write_enabled: false,
                    depth_compare,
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
        let pipe_debug_depth = make_debug_pipe("PipeDebugDepth", wgpu::CompareFunction::LessEqual);
        let pipe_debug_xray = make_debug_pipe("PipeDebugXray", wgpu::CompareFunction::Always);

        let vbuf_bytes = (MAX_DEBUG_VERTICES * std::mem::size_of::<DebugVertex>()) as u64;
        let debug_depth_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DebugDepthVB"),
            size: vbuf_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let debug_xray_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DebugXrayVB"),
            size: vbuf_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cam_model_init = CameraUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            cam_pos: [0.0, 0.91, 2.96, 1.0],
            key_light_dir: [0.42, 0.56, 0.71, 0.0],
            rim_light_dir: [-0.42, 0.45, -0.78, 0.0],
        };
        let cam_model_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("CamModelBuf"),
            contents: bytemuck::bytes_of(&cam_model_init),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let cam_model_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CamModelBG"),
            layout: cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_model_buf.as_entire_binding(),
            }],
        });

        StudioStageResources {
            stage_buf,
            stage_bg,
            cam_model_buf,
            cam_model_bg,
            pipe_floor,
            pipe_debug_depth,
            pipe_debug_xray,
            debug_depth_buf,
            debug_xray_buf,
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
        shield_kind: f32,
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
            params2: [m.mat_kind as f32, m.outline_width, m.rim_boost, m.hair_spec],
            params3: [shield_kind, 0.0, 0.0, 0.0],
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
        verts: &[GpuVertex],
        indices: &[u32],
        mat_idx: usize,
        alpha_mode: u32,
        outline_width: f32,
        dynamic_vb: bool,
    ) -> GpuMesh {
        let usage = if dynamic_vb {
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST
        } else {
            wgpu::BufferUsages::VERTEX
        };
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(if dynamic_vb { "DynVB" } else { "StaticVB" }),
            contents: bytemuck::cast_slice(verts),
            usage,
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
            outline_width,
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
        let proj = Mat4::perspective_rh(fov_y_deg.to_radians(), aspect, 0.20, 12.0);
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

    pub fn set_camera_zup(&self, cam_pos: Vec3, target: Vec3, fov_y_deg: f32) {
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let proj = Mat4::perspective_rh(fov_y_deg.to_radians(), aspect, 0.20, 12.0);
        let view = Mat4::look_at_rh(cam_pos, target, Vec3::Z);
        let vp_zup = proj * view;

        let alpha_flag = if self.core.premultiply_alpha { 2.0 } else { 1.0 };
        let u_world = CameraUniform {
            view_proj: vp_zup.to_cols_array_2d(),
            cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, alpha_flag],
            key_light_dir: [0.42, -0.71, 0.56, 0.0],
            rim_light_dir: [-0.42, 0.78, 0.45, 0.0],
        };
        self.queue.write_buffer(&self.core.cam_buf, 0, bytemuck::bytes_of(&u_world));

        // Mount Y-up VRM mesh into Z-up world via Rx(+PI/2)
        let mount_mat = Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let inv_mount = glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let cam_pos_yup = inv_mount * cam_pos;
        let u_model = CameraUniform {
            view_proj: (vp_zup * mount_mat).to_cols_array_2d(),
            cam_pos: [cam_pos_yup.x, cam_pos_yup.y, cam_pos_yup.z, alpha_flag],
            key_light_dir: [0.42, 0.56, 0.71, 0.0],
            rim_light_dir: [-0.42, 0.45, -0.78, 0.0],
        };
        self.queue.write_buffer(&self.core.studio_stage.cam_model_buf, 0, bytemuck::bytes_of(&u_model));
    }

    fn upload_gpu_frame(&self, avatar: &mut VrmAvatar) {
        if !avatar.gpu_skin_mats.is_empty() {
            self.queue.write_buffer(
                &self.core.skin_mats_buf,
                0,
                bytemuck::cast_slice(&avatar.gpu_skin_mats),
            );
        }
        self.queue.write_buffer(
            &self.core.kt_shield_buf,
            0,
            bytemuck::bytes_of(&avatar.gpu_kt_shield),
        );
        for (i, prim) in avatar.primitives.iter().enumerate() {
            if !prim.visible {
                continue;
            }
            let dirty_morph = prim.has_morphs_static && avatar.morph_dirty.get(i).copied().unwrap_or(false);
            if prim.is_dynamic_vb || dirty_morph {
                self.queue
                    .write_buffer(&self.core.avatar_meshes[i].vb, 0, bytemuck::cast_slice(&prim.gpu_verts));
                if dirty_morph {
                    avatar.morph_dirty[i] = false;
                }
            }
        }
        if avatar.keytar_mode != KeytarMode::Hidden {
            for (i, prop) in avatar.keytar_prims.iter().enumerate() {
                if prop.is_strap {
                    self.queue
                        .write_buffer(&self.core.keytar_meshes[i].0.vb, 0, bytemuck::cast_slice(&prop.gpu_verts));
                }
            }
        }
    }

    fn init_obs_resources(
        device: &wgpu::Device,
        core: &CoreResources,
        format: wgpu::TextureFormat,
    ) -> ObsCaptureResources {
        let size = OBS_IMG_SIZE;
        let (msaa_tex, resolve_tex, depth_tex, _dummy_buf, padded_bpr) =
            Self::create_offscreen_targets(device, format, size, size);

        let make_obs_cam = |cam_pos: Vec3, target: Vec3, label: &str| -> wgpu::BindGroup {
            let proj = Mat4::perspective_rh(38.0_f32.to_radians(), 1.0, 0.20, 12.0);
            let view = Mat4::look_at_rh(cam_pos, target, Vec3::Y);
            let vp = proj * view;
            let u = CameraUniform {
                view_proj: vp.to_cols_array_2d(),
                cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 1.0],
                key_light_dir: [0.42, 0.56, 0.71, 0.0],
                rim_light_dir: [-0.42, 0.45, -0.78, 0.0],
            };
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &core.cam_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            })
        };

        let cam_front_bg = make_obs_cam(Vec3::new(0.0, 1.05, 1.55), Vec3::new(0.0, 1.02, 0.0), "ObsCamFront");
        let cam_side_bg = make_obs_cam(Vec3::new(1.45, 1.08, 0.45), Vec3::new(0.0, 1.02, 0.0), "ObsCamSide");

        let buf_bytes = (padded_bpr * size) as u64;
        let make_slot = |idx: usize| -> ObsReadbackSlot {
            ObsReadbackSlot {
                front_buf: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("ObsFrontBuf{idx}")),
                    size: buf_bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                side_buf: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("ObsSideBuf{idx}")),
                    size: buf_bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(0)),
                pending_maps: Arc::new(AtomicU8::new(0)),
                seq: 0,
                keytar_mode: 0,
                tactile: [0.0; OBS_TACTILE_DIM],
                bone_quats: [0.0; OBS_BONE_QUATS_DIM],
            }
        };

        ObsCaptureResources {
            msaa_tex,
            resolve_tex,
            depth_tex,
            cam_front_bg,
            cam_side_bg,
            padded_bpr,
            slots: [make_slot(0), make_slot(1)],
            next_seq: 1,
        }
    }

    fn unpack_rgb128(data: &[u8], padded_bpr: u32, format: wgpu::TextureFormat) -> [u8; OBS_RGB_BYTES] {
        let mut out = [0u8; OBS_RGB_BYTES];
        let is_bgra = matches!(
            format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let sz = OBS_IMG_SIZE as usize;
        for y in 0..sz {
            let src_row = &data[y * padded_bpr as usize..];
            let dst_off = y * sz * 3;
            for x in 0..sz {
                let s = x * 4;
                let d = dst_off + x * 3;
                if is_bgra {
                    out[d] = src_row[s + 2];
                    out[d + 1] = src_row[s + 1];
                    out[d + 2] = src_row[s];
                } else {
                    out[d] = src_row[s];
                    out[d + 1] = src_row[s + 1];
                    out[d + 2] = src_row[s + 2];
                }
            }
        }
        out
    }

    fn poll_obs_readback(&self) {
        if !self.obs.slots.iter().any(|s| s.state.load(Ordering::Acquire) != 0) {
            return;
        }
        self.device.poll(wgpu::Maintain::Poll);
        for slot in &self.obs.slots {
            if slot.state.load(Ordering::Acquire) == 2 {
                let front_rgb = {
                    let slice = slot.front_buf.slice(..);
                    let data = slice.get_mapped_range();
                    Self::unpack_rgb128(&data, self.obs.padded_bpr, self.core_format)
                };
                slot.front_buf.unmap();

                let side_rgb = {
                    let slice = slot.side_buf.slice(..);
                    let data = slice.get_mapped_range();
                    Self::unpack_rgb128(&data, self.obs.padded_bpr, self.core_format)
                };
                slot.side_buf.unmap();

                let _ = write_obs_packet(
                    Path::new(OBS_SHM_PATH),
                    slot.seq,
                    slot.keytar_mode,
                    &slot.tactile,
                    &slot.bone_quats,
                    &front_rgb,
                    &side_rgb,
                );
                slot.state.store(0, Ordering::Release);
            }
        }
    }

    pub fn render_dual_view_rgb128(&self, avatar: &mut VrmAvatar) -> ([u8; OBS_RGB_BYTES], [u8; OBS_RGB_BYTES]) {
        self.upload_gpu_frame(avatar);
        let msaa_view = self.obs.msaa_tex.create_view(&Default::default());
        let resolve_view = self.obs.resolve_tex.create_view(&Default::default());
        let depth_view = self.obs.depth_tex.create_view(&Default::default());
        let bg = Vec4::new(0.08, 0.09, 0.12, 1.0);
        let sz = OBS_IMG_SIZE;
        let slot = &self.obs.slots[0];

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ObsDualEnc"),
        });

        let copy_tex = |enc: &mut wgpu::CommandEncoder, dst_buf: &wgpu::Buffer| {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.obs.resolve_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: dst_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(self.obs.padded_bpr),
                        rows_per_image: Some(sz),
                    },
                },
                wgpu::Extent3d {
                    width: sz,
                    height: sz,
                    depth_or_array_layers: 1,
                },
            );
        };

        Self::record_avatar_pass_with_cam(
            &self.core,
            &self.obs.cam_front_bg,
            &mut enc,
            &msaa_view,
            &resolve_view,
            &depth_view,
            avatar,
            bg,
        );
        copy_tex(&mut enc, &slot.front_buf);

        Self::record_avatar_pass_with_cam(
            &self.core,
            &self.obs.cam_side_bg,
            &mut enc,
            &msaa_view,
            &resolve_view,
            &depth_view,
            avatar,
            bg,
        );
        copy_tex(&mut enc, &slot.side_buf);

        self.queue.submit(std::iter::once(enc.finish()));

        let f_slice = slot.front_buf.slice(..);
        let s_slice = slot.side_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        let tx2 = tx.clone();
        f_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        s_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx2.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();
        let _ = rx.recv();

        let front_rgb = {
            let data = f_slice.get_mapped_range();
            Self::unpack_rgb128(&data, self.obs.padded_bpr, self.core_format)
        };
        slot.front_buf.unmap();
        let side_rgb = {
            let data = s_slice.get_mapped_range();
            Self::unpack_rgb128(&data, self.obs.padded_bpr, self.core_format)
        };
        slot.side_buf.unmap();
        (front_rgb, side_rgb)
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
        Self::record_avatar_pass_with_cam(
            core,
            &core.cam_bg,
            enc,
            msaa_view,
            resolve_view,
            depth_view,
            avatar,
            bg,
        );
    }

    fn record_avatar_pass_with_cam(
        core: &CoreResources,
        cam_bg: &wgpu::BindGroup,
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

        Self::draw_avatar_meshes(core, cam_bg, &mut rpass, avatar);
    }

    fn draw_avatar_meshes(
        core: &CoreResources,
        cam_bg: &wgpu::BindGroup,
        rpass: &mut wgpu::RenderPass<'_>,
        avatar: &VrmAvatar,
    ) {
        rpass.set_pipeline(&core.pipe_opaque);
        rpass.set_bind_group(0, cam_bg, &[]);
        rpass.set_bind_group(2, &core.skin_bg, &[]);
        for (i, gm) in core.avatar_meshes.iter().enumerate() {
            if avatar.primitives[i].visible && gm.alpha_mode != 2 {
                rpass.set_bind_group(1, &core.mat_bgs[gm.mat_idx], &[]);
                rpass.set_vertex_buffer(0, gm.vb.slice(..));
                rpass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..gm.index_count, 0, 0..1);
            }
        }
        if avatar.keytar_mode != KeytarMode::Hidden {
            let show_strap = avatar.is_keytar_worn_active();
            for (gm, is_strap) in &core.keytar_meshes {
                if *is_strap && !show_strap {
                    continue;
                }
                if gm.alpha_mode != 2 {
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

        // Inverted-hull anime outline pass (color-harmonized ink on opaque/cutout meshes)
        rpass.set_pipeline(&core.pipe_outline);
        rpass.set_bind_group(0, cam_bg, &[]);
        rpass.set_bind_group(2, &core.skin_bg, &[]);
        for (i, gm) in core.avatar_meshes.iter().enumerate() {
            if avatar.primitives[i].visible && gm.alpha_mode < 2 && gm.outline_width > 0.0 {
                rpass.set_bind_group(1, &core.mat_bgs[gm.mat_idx], &[]);
                rpass.set_vertex_buffer(0, gm.vb.slice(..));
                rpass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..gm.index_count, 0, 0..1);
            }
        }
        if avatar.keytar_mode != KeytarMode::Hidden {
            let show_strap = avatar.is_keytar_worn_active();
            for (gm, is_strap) in &core.keytar_meshes {
                if *is_strap && !show_strap {
                    continue;
                }
                if gm.alpha_mode < 2 && gm.outline_width > 0.0 {
                    rpass.set_bind_group(1, &core.mat_bgs[gm.mat_idx], &[]);
                    rpass.set_vertex_buffer(0, gm.vb.slice(..));
                    rpass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..gm.index_count, 0, 0..1);
                }
            }
        }
        for gm in &core.acc_meshes {
            if gm.alpha_mode < 2 && gm.outline_width > 0.0 {
                rpass.set_bind_group(1, &core.mat_bgs[gm.mat_idx], &[]);
                rpass.set_vertex_buffer(0, gm.vb.slice(..));
                rpass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..gm.index_count, 0, 0..1);
            }
        }

        rpass.set_pipeline(&core.pipe_blend);
        rpass.set_bind_group(0, cam_bg, &[]);
        rpass.set_bind_group(2, &core.skin_bg, &[]);
        for (i, gm) in core.avatar_meshes.iter().enumerate() {
            if avatar.primitives[i].visible && gm.alpha_mode == 2 {
                rpass.set_bind_group(1, &core.mat_bgs[gm.mat_idx], &[]);
                rpass.set_vertex_buffer(0, gm.vb.slice(..));
                rpass.set_index_buffer(gm.ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..gm.index_count, 0, 0..1);
            }
        }
    }

    pub fn render_rgba8_studio(
        &self,
        avatar: &mut VrmAvatar,
        bg: Vec4,
        stage: &StageUniform,
        depth_lines: &[DebugVertex],
        xray_lines: &[DebugVertex],
    ) -> Vec<u8> {
        let off = self.offscreen.as_ref().expect("offscreen targets required");
        self.upload_gpu_frame(avatar);

        let st = &self.core.studio_stage;
        self.queue.write_buffer(&st.stage_buf, 0, bytemuck::bytes_of(stage));
        let depth_count = depth_lines.len().min(MAX_DEBUG_VERTICES);
        if depth_count > 0 {
            self.queue.write_buffer(&st.debug_depth_buf, 0, bytemuck::cast_slice(&depth_lines[..depth_count]));
        }
        let xray_count = xray_lines.len().min(MAX_DEBUG_VERTICES);
        if xray_count > 0 {
            self.queue.write_buffer(&st.debug_xray_buf, 0, bytemuck::cast_slice(&xray_lines[..xray_count]));
        }

        let msaa_view = self.msaa_tex.create_view(&Default::default());
        let resolve_view = off.resolve_tex.create_view(&Default::default());
        let depth_view = self.depth_tex.create_view(&Default::default());

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("StudioRenderEnc"),
        });
        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("StudioMainPass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &msaa_view,
                    resolve_target: Some(&resolve_view),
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
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if stage.stage_params[0] > 0.5 {
                rpass.set_pipeline(&st.pipe_floor);
                rpass.set_bind_group(0, &self.core.cam_bg, &[]);
                rpass.set_bind_group(1, &st.stage_bg, &[]);
                rpass.draw(0..6, 0..1);
            }

            Self::draw_avatar_meshes(&self.core, &st.cam_model_bg, &mut rpass, avatar);

            if depth_count > 0 {
                rpass.set_pipeline(&st.pipe_debug_depth);
                rpass.set_bind_group(0, &self.core.cam_bg, &[]);
                rpass.set_vertex_buffer(0, st.debug_depth_buf.slice(..));
                rpass.draw(0..depth_count as u32, 0..1);
            }
            if xray_count > 0 {
                rpass.set_pipeline(&st.pipe_debug_xray);
                rpass.set_bind_group(0, &self.core.cam_bg, &[]);
                rpass.set_vertex_buffer(0, st.debug_xray_buf.slice(..));
                rpass.draw(0..xray_count as u32, 0..1);
            }
        }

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

    pub fn render_rgba8(&self, avatar: &mut VrmAvatar, bg: Vec4) -> Vec<u8> {
        let off = self.offscreen.as_ref().expect("offscreen targets required");
        self.upload_gpu_frame(avatar);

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
        avatar: &mut VrmAvatar,
        ui_ctx: &egui::Context,
        full_output: egui::FullOutput,
        draw_avatar: bool,
        capture_obs: bool,
    ) -> Result<()> {
        self.poll_obs_readback();

        if draw_avatar {
            self.upload_gpu_frame(avatar);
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

        let suboptimal = frame.suboptimal;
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
        if !paint_jobs.is_empty() {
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

        let mut submitted_obs_slot: Option<usize> = None;
        if capture_obs && draw_avatar {
            if let Some(slot_idx) = self
                .obs
                .slots
                .iter()
                .position(|s| s.state.load(Ordering::Acquire) == 0)
            {
                let obs_msaa = self.obs.msaa_tex.create_view(&Default::default());
                let obs_res = self.obs.resolve_tex.create_view(&Default::default());
                let obs_depth = self.obs.depth_tex.create_view(&Default::default());
                let obs_bg = Vec4::new(0.08, 0.09, 0.12, 1.0);
                let sz = OBS_IMG_SIZE;
                let bpr = self.obs.padded_bpr;

                let slot = &mut self.obs.slots[slot_idx];
                slot.seq = self.obs.next_seq;
                self.obs.next_seq = self.obs.next_seq.wrapping_add(1);
                slot.keytar_mode = match avatar.keytar_mode {
                    KeytarMode::Front => 0,
                    KeytarMode::Back => 1,
                    KeytarMode::Hidden => 2,
                    KeytarMode::Stand => 3,
                };
                slot.tactile = avatar.extract_tactile_obs_16();
                slot.bone_quats = avatar.extract_vrm_bone_quats_22();
                slot.pending_maps.store(2, Ordering::Release);
                slot.state.store(1, Ordering::Release);

                Self::record_avatar_pass_with_cam(
                    &self.core,
                    &self.obs.cam_front_bg,
                    &mut enc,
                    &obs_msaa,
                    &obs_res,
                    &obs_depth,
                    avatar,
                    obs_bg,
                );
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.obs.resolve_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &slot.front_buf,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(bpr),
                            rows_per_image: Some(sz),
                        },
                    },
                    wgpu::Extent3d {
                        width: sz,
                        height: sz,
                        depth_or_array_layers: 1,
                    },
                );

                Self::record_avatar_pass_with_cam(
                    &self.core,
                    &self.obs.cam_side_bg,
                    &mut enc,
                    &obs_msaa,
                    &obs_res,
                    &obs_depth,
                    avatar,
                    obs_bg,
                );
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.obs.resolve_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &slot.side_buf,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(bpr),
                            rows_per_image: Some(sz),
                        },
                    },
                    wgpu::Extent3d {
                        width: sz,
                        height: sz,
                        depth_or_array_layers: 1,
                    },
                );
                submitted_obs_slot = Some(slot_idx);
            }
        }

        self.queue.submit(std::iter::once(enc.finish()));
        if let Some(slot_idx) = submitted_obs_slot {
            let slot = &self.obs.slots[slot_idx];
            for buf in [&slot.front_buf, &slot.side_buf] {
                let pending = Arc::clone(&slot.pending_maps);
                let state = Arc::clone(&slot.state);
                buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        if pending.fetch_sub(1, Ordering::AcqRel) == 1 {
                            state.store(2, Ordering::Release);
                        }
                    } else {
                        state.store(0, Ordering::Release);
                    }
                });
            }
        }
        self.device.poll(wgpu::Maintain::Poll);
        frame.present();
        if suboptimal {
            win.surface.configure(&self.device, &win.config);
        }
        Ok(())
    }
}
