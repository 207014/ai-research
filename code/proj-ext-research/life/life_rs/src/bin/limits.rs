use burn::backend::wgpu::{graphics::Vulkan, init_setup, RuntimeOptions, WgpuDevice};

fn show(tag: &str, device: WgpuDevice) {
    let setup = init_setup::<Vulkan>(&device, RuntimeOptions::default());
    let info = setup.adapter.get_info();
    println!("[{tag}] adapter name   = {}", info.name);
    println!("[{tag}] vendor/device = {} / {}", info.vendor, info.device);
    println!("[{tag}] backend       = {:?}", info.backend);
    println!("[{tag}] device_type   = {:?}", info.device_type);
    let l = setup.device.limits();
    println!("[{tag}] max_buffer_size = {} MB", l.max_buffer_size / 1024 / 1024);
    println!("[{tag}] max_storage_buffer_binding_size = {} MB", l.max_storage_buffer_binding_size / 1024 / 1024);
    println!("[{tag}] max_storage_buffers_per_shader_stage = {}", l.max_storage_buffers_per_shader_stage);
    println!("[{tag}] max_compute_workgroup_storage_size = {} KB", l.max_compute_workgroup_storage_size / 1024);
    for mb in [1u64, 16, 64, 128, 256, 512, 1024, 2048] {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            setup.device.create_buffer(&wgpu::BufferDescriptor {
                label: None, size: mb * 1024 * 1024,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            })
        }));
        println!("[{tag}] create_buffer {} MB: {}", mb, if r.is_ok() { "OK" } else { "FAIL" });
    }
}

fn main() {
    show("default", WgpuDevice::default());
    show("DiscreteGpu(0)", WgpuDevice::DiscreteGpu(0));
}