use burn::backend::wgpu::{init_setup, init_device, graphics::AutoGraphicsApi, WgpuDevice, RuntimeOptions};
use burn::backend::Wgpu;
use burn::prelude::*;
use cubecl_runtime::memory_management::{MemoryConfiguration, MemoryPoolOptions, PoolType};

fn mem_config() -> MemoryConfiguration {
    const MB: u64 = 1024 * 1024;
    MemoryConfiguration::Custom {
        pool_options: vec![
            MemoryPoolOptions { pool_type: PoolType::ExclusivePages { max_alloc_size: 0 }, dealloc_period: None },
            MemoryPoolOptions { pool_type: PoolType::SlicedPages { page_size: 32 * MB, max_slice_size: 4 * MB }, dealloc_period: None },
            MemoryPoolOptions { pool_type: PoolType::SlicedPages { page_size: 128 * MB, max_slice_size: 32 * MB }, dealloc_period: None },
            MemoryPoolOptions { pool_type: PoolType::SlicedPages { page_size: 512 * MB, max_slice_size: 512 * MB }, dealloc_period: None },
        ],
    }
}

fn main() {
    let dev = WgpuDevice::DiscreteGpu(0);
    let setup = init_setup::<AutoGraphicsApi>(&dev, RuntimeOptions { memory_config: mem_config(), ..Default::default() });
    let device = init_device(setup, RuntimeOptions { memory_config: mem_config(), ..Default::default() });
    println!("minimal clean alloc test (64 MB):");
    let n = 16 * 1_000_000; // 64 MB
    let t = Tensor::<Wgpu<f32, i32>, 1>::zeros([n], &device);
    let s = t.clone().sum().into_scalar();
    println!("  ok 64 MB sum={}", s);
    drop(t);
    println!("DONE_CLEAN");
}