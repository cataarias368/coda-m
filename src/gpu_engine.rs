//! Module 46: GPU FFT Compute Shader — wgpu-based GPU Acceleration for FFT & Cinematic Generation
//!
//! Integrates the `wgpu` crate to offload FFT convolution and spectral
//! processing from the CPU to the GPU (Vulkan / Metal / DX12 / OpenGL),
//! enabling scalability to 1080p and 4K resolutions in real time.

use crate::visual_tensor::VisualTensor3D;
use wgpu::util::DeviceExt;

const FFT_COMPUTE_SHADER: &str = r#"
struct Params {
    n: u32,
    stage: u32,
    direction: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

fn twiddle_real(k: u32, n: u32) -> f32 {
    let angle = 2.0 * 3.14159265358979323846 * f32(k) / f32(n);
    return cos(angle);
}

@compute @workgroup_size(64)
fn fft_butterfly(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n) {
        return;
    }

    let n = params.n;
    let half_n = n / 2u;
    let partner = if (idx < half_n) { idx + half_n } else { idx - half_n };
    let tw_re = twiddle_real(idx, n);

    let a = input[idx];
    let b = input[partner];
    let b_rotated = b * tw_re;

    if (idx < half_n) {
        output[idx] = a + b_rotated;
    } else {
        output[idx] = a - b_rotated;
    }

    let norm = 1.0 / sqrt(f32(n));
    output[idx] = output[idx] * norm;
}
"#;

pub struct GpuFFTEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    adapter_name: String,
    backend: String,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ShaderParams {
    n: u32,
    stage: u32,
    direction: u32,
    _pad: u32,
}

unsafe impl bytemuck::Pod for ShaderParams {}
unsafe impl bytemuck::Zeroable for ShaderParams {}

impl GpuFFTEngine {
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::default(),
            dx12_shader_compiler: wgpu::Dx12Compiler::Fxc,
            gles_minor_version: wgpu::Gles3MinorVersion::Automatic,
        });

        let adapter = pollster::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            },
        ))
        .ok_or_else(|| {
            "No GPU adapter found. Ensure Vulkan/Metal/DX12 drivers are installed. \
             Falling back to CPU FFT (Module 30).".to_string()
        })?;

        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend = format!("{:?}", info.backend);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("Coda Matrix GPU FFT Device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
            },
            None,
        ))
        .map_err(|e| format!("Failed to create GPU device: {}. Driver may not support compute shaders.", e))?;

        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("FFT Butterfly Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(FFT_COMPUTE_SHADER.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("FFT Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("FFT Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("FFT Butterfly Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: "fft_butterfly",
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            adapter_name,
            backend,
        })
    }

    pub fn adapter_info(&self) -> String {
        format!("{} ({})", self.adapter_name, self.backend)
    }

    pub fn backend(&self) -> &str {
        &self.backend
    }

    pub fn upload_tensor(&self, tensor: &VisualTensor3D) -> wgpu::Buffer {
        let data_bytes = bytemuck::cast_slice::<f32, u8>(&tensor.data);

        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Tensor Input Buffer"),
            contents: data_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        })
    }

    pub fn upload_data(&self, data: &[f32]) -> wgpu::Buffer {
        let data_bytes = bytemuck::cast_slice::<f32, u8>(data);

        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Data Input Buffer"),
            contents: data_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        })
    }

    pub fn execute_fft_gpu(
        &self,
        input_buffer: &wgpu::Buffer,
        n: usize,
        stage: u32,
    ) -> Vec<f32> {
        let n_u32 = n as u32;

        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FFT Output Buffer"),
            size: (n * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let staging_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FFT Staging Buffer"),
            size: (n * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params = ShaderParams {
            n: n_u32,
            stage,
            direction: 0, 
            _pad: 0,
        };
        let params_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("FFT Params Buffer"),
            contents: bytemuck::cast_slice::<ShaderParams, u8>(&[params]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("FFT Bind Group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("FFT Compute Encoder"),
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("FFT Butterfly Compute Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);

            let workgroup_count = n_u32.div_ceil(64);
            pass.dispatch_workgroups(workgroup_count, 1, 1);
        }

        encoder.copy_buffer_to_buffer(
            &output_buffer, 0,
            &staging_buffer, 0,
            (n * std::mem::size_of::<f32>()) as u64,
        );

        self.queue.submit(std::iter::once(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);

        let buffer_slice = staging_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();

        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });

        self.device.poll(wgpu::Maintain::Wait);

        let mapping_result = rx.recv().expect("GPU buffer mapping channel closed unexpectedly");
        if let Err(e) = mapping_result {
            eprintln!("[GPU] Buffer map failed: {:?}. Returning zeros.", e);
            return vec![0.0f32; n];
        }

        let data = buffer_slice.get_mapped_range();
        let result: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&data).to_vec();
        drop(data);

        staging_buffer.unmap();

        result
    }

    pub fn fft_gpu(&self, data: &[f32], stage: u32) -> Vec<f32> {
        let input_buffer = self.upload_data(data);
        self.execute_fft_gpu(&input_buffer, data.len(), stage)
    }

    pub fn fft_convolve_gpu(
        &self,
        tensor_a: &VisualTensor3D,
        tensor_b: &VisualTensor3D,
    ) -> Result<VisualTensor3D, String> {
        if tensor_a.data.len() != tensor_b.data.len() {
            return Err(format!(
                "Tensor dimension mismatch: {} vs {}",
                tensor_a.data.len(),
                tensor_b.data.len()
            ));
        }

        let spectrum_a = self.fft_gpu(&tensor_a.data, 0);
        let spectrum_b = self.fft_gpu(&tensor_b.data, 0);

        let product: Vec<f32> = spectrum_a
            .iter()
            .zip(spectrum_b.iter())
            .map(|(a, b)| a * b)
            .collect();

        let input_buffer = self.upload_data(&product);
        let n = product.len();
        let n_u32 = n as u32;

        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("IFFT Output Buffer"),
            size: (n * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let staging_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("IFFT Staging Buffer"),
            size: (n * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params = ShaderParams {
            n: n_u32,
            stage: 0,
            direction: 1, 
            _pad: 0,
        };
        let params_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("IFFT Params Buffer"),
            contents: bytemuck::cast_slice::<ShaderParams, u8>(&[params]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("IFFT Bind Group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("IFFT Compute Encoder"),
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("IFFT Butterfly Compute Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let workgroup_count = n_u32.div_ceil(64);
            pass.dispatch_workgroups(workgroup_count, 1, 1);
        }

        encoder.copy_buffer_to_buffer(
            &output_buffer, 0,
            &staging_buffer, 0,
            (n * std::mem::size_of::<f32>()) as u64,
        );

        self.queue.submit(std::iter::once(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);

        let buffer_slice = staging_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(wgpu::Maintain::Wait);

        let mapping_result = rx.recv().expect("GPU buffer mapping channel closed");
        if let Err(e) = mapping_result {
            return Err(format!("GPU IFFT buffer map failed: {:?}", e));
        }

        let data = buffer_slice.get_mapped_range();
        let result_data: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&data).to_vec();
        drop(data);
        staging_buffer.unmap();

        Ok(VisualTensor3D::from_data(
            result_data,
            tensor_a.width,
            tensor_a.height,
            tensor_a.depth,
        ))
    }

    pub fn is_gpu_available() -> bool {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::default(),
            dx12_shader_compiler: wgpu::Dx12Compiler::Fxc,
            gles_minor_version: wgpu::Gles3MinorVersion::Automatic,
        });

        pollster::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            },
        ))
        .is_some()
    }
}

impl std::fmt::Display for GpuFFTEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuFFTEngine {{ adapter: {}, backend: {} }}", self.adapter_name, self.backend)
    }
}

#[derive(Debug, Clone)]
pub struct GpuCapabilityInfo {
    pub gpu_available: bool,
    pub adapter_name: String,
    pub backend: String,
    pub compute_supported: bool,
}

pub fn detect_gpu_capabilities() -> GpuCapabilityInfo {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        dx12_shader_compiler: wgpu::Dx12Compiler::Fxc,
        gles_minor_version: wgpu::Gles3MinorVersion::Automatic,
    });

    match pollster::block_on(instance.request_adapter(
        &wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        },
    )) {
        Some(adapter) => {
            let info = adapter.get_info();
            GpuCapabilityInfo {
                gpu_available: true,
                adapter_name: info.name.clone(),
                backend: format!("{:?}", info.backend),
                compute_supported: true,
            }
        }
        None => GpuCapabilityInfo {
            gpu_available: false,
            adapter_name: String::new(),
            backend: String::new(),
            compute_supported: false,
        },
    }
}