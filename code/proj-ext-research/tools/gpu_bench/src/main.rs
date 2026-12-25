use std::sync::mpsc;
use std::time::{Duration, Instant};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindingResource, Buffer, BufferBinding,
    BufferDescriptor, BufferUsages, CommandEncoderDescriptor, ComputePass, ComputePassDescriptor,
    ComputePipeline, ComputePipelineDescriptor, Device, DeviceDescriptor, Instance,
    InstanceDescriptor, Maintain, MapMode, Queue, RequestAdapterOptions, ShaderModuleDescriptor,
    ShaderSource,
};

fn storage_buffer(device: &Device, label: &str, bytes: u64, copy_src: bool) -> Buffer {
    let mut usage = BufferUsages::STORAGE | BufferUsages::COPY_DST;
    if copy_src {
        usage |= BufferUsages::COPY_SRC;
    }
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage,
        mapped_at_creation: false,
    })
}

fn dispatch_2d(pass: &mut ComputePass, invocations: u32) {
    let workgroups = (invocations + 255) / 256;
    let x = workgroups.min(65535);
    let y = (workgroups + x - 1) / x;
    pass.dispatch_workgroups(x, y, 1);
}

fn bind_group(device: &Device, pipeline: &ComputePipeline, entries: &[(u32, &Buffer)]) -> BindGroup {
    let entries = entries
        .iter()
        .map(|(binding, buffer)| BindGroupEntry {
            binding: *binding,
            resource: BindingResource::Buffer(BufferBinding {
                buffer,
                offset: 0,
                size: None,
            }),
        })
        .collect::<Vec<_>>();
    device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn pipeline_entry(device: &Device, path: &str, entry: &str) -> ComputePipeline {
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some(path),
        source: ShaderSource::Wgsl(std::fs::read_to_string(path).unwrap().into()),
    });
    device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(path),
        layout: None,
        module: &module,
        entry_point: entry,
        compilation_options: Default::default(),
    })
}
fn pipeline(device: &Device, path: &str) -> ComputePipeline {
    pipeline_entry(device, path, "main")
}

fn dispatch(device: &Device, queue: &Queue, pipeline: &ComputePipeline, bind: &BindGroup, x: u32, y: u32) {
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
    queue.submit(std::iter::once(encoder.finish()));
    device.poll(Maintain::Wait);
}

fn read_f32(device: &Device, queue: &Queue, source: &Buffer, count: usize) -> Vec<f32> {
    let bytes = (count * std::mem::size_of::<f32>()) as u64;
    let target = device.create_buffer(&BufferDescriptor {
        label: Some("readback"),
        size: bytes,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    encoder.copy_buffer_to_buffer(source, 0, &target, 0, bytes);
    queue.submit(std::iter::once(encoder.finish()));
    let slice = target.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(MapMode::Read, move |result| tx.send(result).unwrap());
    device.poll(Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range();
    let out = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
    drop(mapped);
    target.unmap();
    out
}

fn read_u32(device: &Device, queue: &Queue, source: &Buffer, count: usize) -> Vec<u32> {
    let bytes = (count * std::mem::size_of::<u32>()) as u64;
    let target = device.create_buffer(&BufferDescriptor {
        label: Some("readback-u32"),
        size: bytes,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    encoder.copy_buffer_to_buffer(source, 0, &target, 0, bytes);
    queue.submit(std::iter::once(encoder.finish()));
    let slice = target.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(MapMode::Read, move |result| tx.send(result).unwrap());
    device.poll(Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range();
    let out = bytemuck::cast_slice::<u8, u32>(&mapped).to_vec();
    drop(mapped);
    target.unmap();
    out
}

fn matmul_bench(device: &Device, queue: &Queue) {
    const DIM: usize = 2048;
    const ITERS: usize = 10;
    let a: Vec<f32> = (0..DIM * DIM)
        .map(|i| ((i * 17) % 101) as f32 / 101.0 - 0.5)
        .collect();
    let b: Vec<f32> = (0..DIM * DIM)
        .map(|i| ((i * 31) % 103) as f32 / 103.0 - 0.5)
        .collect();
    let ab = storage_buffer(device, "A", (DIM * DIM * 4) as u64, false);
    let bb = storage_buffer(device, "B", (DIM * DIM * 4) as u64, false);
    let cb = storage_buffer(device, "C", (DIM * DIM * 4) as u64, true);
    let params = device.create_buffer(&BufferDescriptor {
        label: Some("matmul params"),
        size: 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&ab, 0, bytemuck::cast_slice(&a));
    queue.write_buffer(&bb, 0, bytemuck::cast_slice(&b));
    queue.write_buffer(
        &params,
        0,
        bytemuck::cast_slice(&[DIM as u32, DIM as u32, DIM as u32, 0u32]),
    );
    let pipe = pipeline(device, "src/matmul.wgsl");
    let bind = bind_group(device, &pipe, &[(0, &ab), (1, &bb), (2, &cb), (3, &params)]);
    for _ in 0..2 {
        dispatch(device, queue, &pipe, &bind, (DIM / 8) as u32, (DIM / 8) as u32);
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut active_ms = 0.0;
    let wall = Instant::now();
    for _ in 0..ITERS {
        let t = Instant::now();
        dispatch(device, queue, &pipe, &bind, (DIM / 8) as u32, (DIM / 8) as u32);
        active_ms += t.elapsed().as_secs_f64() * 1000.0;
        std::thread::sleep(Duration::from_millis(2));
    }
    let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
    let c = read_f32(device, queue, &cb, DIM * DIM);
    let mut max_error = 0.0f32;
    for i in 0..32 {
        let idx = (i * 7919) % (DIM * DIM);
        let row = idx / DIM;
        let col = idx % DIM;
        let mut reference = 0.0f32;
        for k in 0..DIM {
            reference += a[row * DIM + k] * b[k * DIM + col];
        }
        max_error = max_error.max((c[idx] - reference).abs());
    }
    assert!(max_error < 1e-3, "matmul max error {max_error}");
    let gflops = 2.0 * DIM as f64 * DIM as f64 * DIM as f64 / 1e9;
    let total = gflops * ITERS as f64;
    println!(
        "matmul {}^3: correct max_err={:.3e}; active={:.1}ms/{:.2}ms per dispatch; {:.3} TFLOP/s active, {:.3} TFLOP/s incl 2ms pacing",
        DIM,
        max_error,
        active_ms,
        active_ms / ITERS as f64,
        total / (active_ms / 1000.0) / 1000.0,
        total / (wall_ms / 1000.0) / 1000.0
    );
}

fn softmax_bench(device: &Device, queue: &Queue) {
    const ROWS: usize = 16384;
    const Z: usize = 256;
    const ITERS: usize = 10;
    let x: Vec<f32> = (0..ROWS * Z)
        .map(|i| ((i * 13) % 1000) as f32 / 1000.0 * 4.0 - 2.0)
        .collect();
    let xb = storage_buffer(device, "X", (ROWS * Z * 4) as u64, false);
    let yb = storage_buffer(device, "Y", (ROWS * Z * 4) as u64, true);
    let params = device.create_buffer(&BufferDescriptor {
        label: Some("softmax params"),
        size: 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&xb, 0, bytemuck::cast_slice(&x));
    queue.write_buffer(
        &params,
        0,
        bytemuck::cast_slice(&[ROWS as u32, Z as u32, 0u32, 0u32]),
    );
    let pipe = pipeline(device, "src/softmax.wgsl");
    let bind = bind_group(device, &pipe, &[(0, &xb), (1, &yb), (2, &params)]);
    for _ in 0..2 {
        dispatch(device, queue, &pipe, &bind, ROWS as u32, 1);
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut active_ms = 0.0;
    let wall = Instant::now();
    for _ in 0..ITERS {
        let t = Instant::now();
        dispatch(device, queue, &pipe, &bind, ROWS as u32, 1);
        active_ms += t.elapsed().as_secs_f64() * 1000.0;
        std::thread::sleep(Duration::from_millis(2));
    }
    let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
    let y = read_f32(device, queue, &yb, ROWS * Z);
    let mut mx = -f32::INFINITY;
    for &v in &x[..Z] {
        mx = mx.max(v);
    }
    let mut denom = 0.0f32;
    for &v in &x[..Z] {
        denom += (v - mx).exp();
    }
    let mut max_error = 0.0f32;
    let mut sum = 0.0f32;
    for z in 0..Z {
        sum += y[z];
        max_error = max_error.max((y[z] - (x[z] - mx).exp() / denom).abs());
    }
    assert!(max_error < 1e-5 && (sum - 1.0).abs() < 1e-5);
    let elems = ROWS * Z;
    let total = elems * ITERS;
    println!(
        "softmax rows={} z={}: correct max_err={:.3e}, row_sum={:.6}; active={:.1}ms/{:.2}ms per dispatch; {:.1} Mexp/s active, {:.1} Mexp/s incl 2ms pacing",
        ROWS,
        Z,
        max_error,
        sum,
        active_ms,
        active_ms / ITERS as f64,
        total as f64 / (active_ms / 1000.0) / 1e6,
        total as f64 / (wall_ms / 1000.0) / 1e6
    );
}

fn softmax_top4_bench(device: &Device, queue: &Queue) {
    const ROWS: usize = 16384;
    const Z: usize = 256;
    const ITERS: usize = 10;
    let x: Vec<f32> = (0..ROWS * Z)
        .map(|i| ((i * 13) % 1000) as f32 / 1000.0 * 4.0 - 2.0)
        .collect();
    let mut cpu_top_v = vec![0.0f32; ROWS * 4];
    let mut cpu_top_i = vec![0u32; ROWS * 4];
    let mut cpu_probs = vec![0.0f32; ROWS * Z];
    let cpu = Instant::now();
    for row in 0..ROWS {
        let base = row * Z;
        let mut tv = [f32::NEG_INFINITY; 4];
        let mut ti = [u32::MAX; 4];
        for z in 0..Z {
            let v = x[base + z];
            let idx = z as u32;
            for k in 0..4 {
                if v > tv[k] || (v == tv[k] && idx < ti[k]) {
                    for j in (k + 1..4).rev() {
                        tv[j] = tv[j - 1];
                        ti[j] = ti[j - 1];
                    }
                    tv[k] = v;
                    ti[k] = idx;
                    break;
                }
            }
        }
        let mut denom = 0.0f32;
        for z in 0..Z {
            denom += (x[base + z] - tv[0]).exp();
        }
        for z in 0..Z {
            cpu_probs[base + z] = (x[base + z] - tv[0]).exp() / denom;
        }
        for k in 0..4 {
            cpu_top_v[row * 4 + k] = tv[k];
            cpu_top_i[row * 4 + k] = ti[k];
        }
    }
    let cpu_ms = cpu.elapsed().as_secs_f64() * 1000.0;

    let xb = storage_buffer(device, "X-top4", (ROWS * Z * 4) as u64, false);
    let yb = storage_buffer(device, "Y-top4", (ROWS * Z * 4) as u64, true);
    let tvb = storage_buffer(device, "top-values", (ROWS * 4 * 4) as u64, true);
    let tib = storage_buffer(device, "top-indices", (ROWS * 4 * 4) as u64, true);
    let params = device.create_buffer(&BufferDescriptor {
        label: Some("top4 params"),
        size: 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&xb, 0, bytemuck::cast_slice(&x));
    queue.write_buffer(
        &params,
        0,
        bytemuck::cast_slice(&[ROWS as u32, Z as u32, 0u32, 0u32]),
    );
    let pipe = pipeline(device, "src/softmax_top4.wgsl");
    let bind = bind_group(
        device,
        &pipe,
        &[(0, &xb), (1, &yb), (2, &tvb), (3, &tib), (4, &params)],
    );
    for _ in 0..2 {
        dispatch(device, queue, &pipe, &bind, ROWS as u32, 1);
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut active_ms = 0.0;
    let wall = Instant::now();
    for _ in 0..ITERS {
        let t = Instant::now();
        dispatch(device, queue, &pipe, &bind, ROWS as u32, 1);
        active_ms += t.elapsed().as_secs_f64() * 1000.0;
        std::thread::sleep(Duration::from_millis(2));
    }
    let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
    let y = read_f32(device, queue, &yb, ROWS * Z);
    let tv = read_f32(device, queue, &tvb, ROWS * 4);
    let ti = read_u32(device, queue, &tib, ROWS * 4);
    let mut max_value_error = 0.0f32;
    let mut max_prob_error = 0.0f32;
    for row in 0..64 {
        for k in 0..4 {
            assert_eq!(ti[row * 4 + k], cpu_top_i[row * 4 + k]);
            max_value_error = max_value_error.max((tv[row * 4 + k] - cpu_top_v[row * 4 + k]).abs());
        }
        for z in 0..Z {
            max_prob_error = max_prob_error.max((y[row * Z + z] - cpu_probs[row * Z + z]).abs());
        }
    }
    assert!(max_value_error < 1e-6 && max_prob_error < 1e-6);
    let per_dispatch_ms = active_ms / ITERS as f64;
    println!(
        "softmax+top4 rows={} z={}: correct indices, value_err={:.3e}, prob_err={:.3e}; CPU={:.1}ms, GPU active={:.1}ms/{:.2}ms per dispatch; {:.1} Mrow/s active, {:.1} Mrow/s paced; same-shape speedup={:.1}x",
        ROWS,
        Z,
        max_value_error,
        max_prob_error,
        cpu_ms,
        active_ms,
        per_dispatch_ms,
        ROWS as f64 / (active_ms / 1000.0) / 1e6,
        ROWS as f64 / (wall_ms / 1000.0) / 1e6,
        cpu_ms / per_dispatch_ms
    );
}

fn median3(mut f: impl FnMut()) -> f64 {
    let mut vals = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        f();
        vals.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    vals[1]
}

fn timed_dispatches(
    device: &Device,
    queue: &Queue,
    pipe: &ComputePipeline,
    bind: &BindGroup,
    workgroups: u32,
    iters: usize,
) -> (f64, f64) {
    for _ in 0..2 {
        dispatch(device, queue, pipe, bind, workgroups, 1);
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut active_ms = 0.0;
    let wall = Instant::now();
    for _ in 0..iters {
        let t = Instant::now();
        dispatch(device, queue, pipe, bind, workgroups, 1);
        active_ms += t.elapsed().as_secs_f64() * 1000.0;
        std::thread::sleep(Duration::from_millis(2));
    }
    (active_ms / iters as f64, wall.elapsed().as_secs_f64() * 1000.0)
}

fn primitives_bench(device: &Device, queue: &Queue) {
    const ITERS: usize = 10;
    {
        const N: usize = 1_000_000;
        const D: usize = 8;
        const P: usize = 65536;
        let indices: Vec<f32> = (0..N).map(|i| ((i * 31) % P) as f32).collect();
        let values: Vec<f32> = (0..P * D).map(|i| ((i * 17) % 101) as f32 / 101.0).collect();
        let mut cpu = vec![0.0f32; N * D];
        let cpu_ms = median3(|| {
            for i in 0..N * D {
                let row = i / D;
                let col = i % D;
                cpu[i] = values[indices[row] as usize * D + col];
            }
        });
        let ib = storage_buffer(device, "gather-indices", (N * 4) as u64, false);
        let vb = storage_buffer(device, "gather-values", (P * D * 4) as u64, false);
        let ob = storage_buffer(device, "gather-out", (N * D * 4) as u64, true);
        let params = device.create_buffer(&BufferDescriptor {
            label: Some("gather-params"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&ib, 0, bytemuck::cast_slice(&indices));
        queue.write_buffer(&vb, 0, bytemuck::cast_slice(&values));
        queue.write_buffer(&params, 0, bytemuck::cast_slice(&[N as u32, D as u32, P as u32, 0u32]));
        let pipe = pipeline_entry(device, "src/primitives.wgsl", "gather");
        let bind = bind_group(device, &pipe, &[(0, &ib), (1, &vb), (2, &ob), (3, &params)]);
        let (gpu_ms, _) = timed_dispatches(device, queue, &pipe, &bind, (N * D / 256) as u32, ITERS);
        let out = read_f32(device, queue, &ob, N * D);
        let err = out.iter().zip(cpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err == 0.0);
        println!("gather N={N} d={D}: exact; CPU={cpu_ms:.2}ms, GPU={gpu_ms:.2}ms/dispatch, speedup={:.1}x", cpu_ms / gpu_ms);
    }
    {
        const TABLE: usize = 1 << 20;
        const Q: usize = 1 << 20;
        let mut keys = vec![-1.0f32; TABLE];
        let mut vals = vec![0.0f32; TABLE];
        for i in 0..TABLE / 2 {
            let key = (i as u32) * 2 + 1;
            let mut pos = (key.wrapping_mul(2654435761) as usize) & (TABLE - 1);
            while keys[pos] >= 0.0 {
                pos = (pos + 1) & (TABLE - 1);
            }
            keys[pos] = key as f32;
            vals[pos] = ((i * 13) % 1000) as f32 / 1000.0;
        }
        let queries: Vec<f32> = (0..Q).map(|i| (((i * 7919) % (TABLE / 2)) as u32 * 2 + 1) as f32).collect();
        let mut cpu = vec![0.0f32; Q];
        let cpu_ms = median3(|| {
            for i in 0..Q {
                let q = queries[i] as u32;
                let mut pos = (q.wrapping_mul(2654435761) as usize) & (TABLE - 1);
                while keys[pos] >= 0.0 && keys[pos] as u32 != q {
                    pos = (pos + 1) & (TABLE - 1);
                }
                cpu[i] = if keys[pos] >= 0.0 { vals[pos] } else { 0.0 };
            }
        });
        let qb = storage_buffer(device, "hash-queries", (Q * 4) as u64, false);
        let kb = storage_buffer(device, "hash-keys", (TABLE * 4) as u64, false);
        let eb = storage_buffer(device, "hash-vals", (TABLE * 4) as u64, false);
        let ob = storage_buffer(device, "hash-out", (Q * 4) as u64, true);
        let params = device.create_buffer(&BufferDescriptor {
            label: Some("hash-params"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&qb, 0, bytemuck::cast_slice(&queries));
        queue.write_buffer(&kb, 0, bytemuck::cast_slice(&keys));
        queue.write_buffer(&eb, 0, bytemuck::cast_slice(&vals));
        queue.write_buffer(&params, 0, bytemuck::cast_slice(&[TABLE as u32, 0u32, 0u32, 0u32]));
        let pipe = pipeline_entry(device, "src/primitives.wgsl", "hash_lookup");
        let bind = bind_group(device, &pipe, &[(0, &qb), (1, &kb), (2, &ob), (3, &params), (4, &eb)]);
        let (gpu_ms, _) = timed_dispatches(device, queue, &pipe, &bind, (Q / 256) as u32, ITERS);
        let out = read_f32(device, queue, &ob, Q);
        let err = out.iter().zip(cpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err == 0.0);
        println!("hash table={TABLE} load=0.5 Q={Q}: exact; CPU={cpu_ms:.2}ms, GPU={gpu_ms:.2}ms/dispatch, speedup={:.1}x", cpu_ms / gpu_ms);
    }
    {
        const BATCH: usize = 8192;
        const D: usize = 32;
        let f: Vec<f32> = (0..BATCH * D * D).map(|i| ((i * 7) % 29) as f32 / 29.0 - 0.5).collect();
        let v: Vec<f32> = (0..BATCH * D).map(|i| ((i * 11) % 31) as f32 / 31.0 - 0.5).collect();
        let mut cpu = vec![0.0f32; BATCH * D];
        let cpu_ms = median3(|| {
            for batch in 0..BATCH {
                for col in 0..D {
                    let mut sum = 0.0f32;
                    for q in 0..D {
                        sum += f[(batch * D + col) * D + q] * v[batch * D + q];
                    }
                    cpu[batch * D + col] = sum;
                }
            }
        });
        let fb = storage_buffer(device, "fisher", (BATCH * D * D * 4) as u64, false);
        let vb = storage_buffer(device, "fisher-v", (BATCH * D * 4) as u64, false);
        let ob = storage_buffer(device, "fisher-out", (BATCH * D * 4) as u64, true);
        let params = device.create_buffer(&BufferDescriptor {
            label: Some("fisher-params"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&fb, 0, bytemuck::cast_slice(&f));
        queue.write_buffer(&vb, 0, bytemuck::cast_slice(&v));
        queue.write_buffer(&params, 0, bytemuck::cast_slice(&[BATCH as u32, D as u32, 0u32, 0u32]));
        let pipe = pipeline_entry(device, "src/primitives.wgsl", "fisher_matvec");
        let bind = bind_group(device, &pipe, &[(0, &fb), (1, &vb), (2, &ob), (3, &params)]);
        let (gpu_ms, _) = timed_dispatches(device, queue, &pipe, &bind, (BATCH * D / 256) as u32, ITERS);
        let out = read_f32(device, queue, &ob, BATCH * D);
        let err = out.iter().zip(cpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-6);
        println!("fisher matvec batch={BATCH} d={D}: max_err={err:.3e}; CPU={cpu_ms:.2}ms, GPU={gpu_ms:.2}ms/dispatch, speedup={:.1}x", cpu_ms / gpu_ms);
    }
    {
        const N: usize = 1 << 22;
        let x: Vec<f32> = (0..N).map(|i| ((i * 13) % 1000) as f32 / 1000.0 * 8.0 - 4.0).collect();
        let mut cpu = vec![0.0f32; N];
        let cpu_ms = median3(|| {
            for i in 0..N {
                cpu[i] = 1.0 / (1.0 + (-x[i]).exp());
            }
        });
        let xb = storage_buffer(device, "sigmoid-x", (N * 4) as u64, false);
        let ob = storage_buffer(device, "sigmoid-out", (N * 4) as u64, true);
        queue.write_buffer(&xb, 0, bytemuck::cast_slice(&x));
        let pipe = pipeline_entry(device, "src/primitives.wgsl", "sigmoid");
        let bind = bind_group(device, &pipe, &[(0, &xb), (2, &ob)]);
        let (gpu_ms, _) = timed_dispatches(device, queue, &pipe, &bind, (N / 256) as u32, ITERS);
        let out = read_f32(device, queue, &ob, N);
        let err = out.iter().zip(cpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-6);
        println!("sigmoid N={N}: max_err={err:.3e}; CPU={cpu_ms:.2}ms, GPU={gpu_ms:.2}ms/dispatch, speedup={:.1}x", cpu_ms / gpu_ms);
    }
}

fn model_inference_bench(device: &Device, queue: &Queue) {
    let fixture = "D:/研究/tmp/wallclock_model.bin";
    if !std::path::Path::new(fixture).exists() {
        println!("model inference skipped: run tools/export_wallclock_model.js first");
        return;
    }
    let data = std::fs::read(fixture).expect("read model fixture");
    if &data[0..5] != b"UPRM1" { panic!("bad model fixture magic"); }
    let v = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let d = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let k = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
    let n = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;
    let mut off = 24usize;
    let take_f32 = |buf: &[u8], off: &mut usize, count: usize| -> Vec<f32> {
        let bytes = &buf[*off..*off + count * 4];
        *off += count * 4;
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let take_u8 = |buf: &[u8], off: &mut usize, count: usize| {
        let bytes = buf[*off..*off + count].to_vec();
        *off += count;
        bytes
    };
    let e = take_f32(&data, &mut off, v * d);
    let u = take_f32(&data, &mut off, d * v);
    let b = take_f32(&data, &mut off, v);
    let ctx = take_u8(&data, &mut off, n * k).into_iter().map(|x| x as u32).collect::<Vec<_>>();
    let target = take_u8(&data, &mut off, n).into_iter().map(|x| x as u32).collect::<Vec<_>>();
    let lookup = take_f32(&data, &mut off, n);
    let gate = take_f32(&data, &mut off, n);
    let fixed_gate = vec![0.75f32; n];

    let cpu_losses = |lam: &[f32]| {
        let mut losses = vec![0.0f32; n];
        for i in 0..n {
            let mut h = [0.0f32; 16];
            for q in 0..d { h[q] = 0.0; }
            for j in 0..k {
                let c = ctx[i * k + j] as usize;
                for q in 0..d { h[q] += e[c * d + q]; }
            }
            let mut logits = [0.0f32; 48];
            let mut mx = f32::NEG_INFINITY;
            let mut target_logit = 0.0f32;
            for vv in 0..v {
                let mut s = b[vv];
                for q in 0..d { s += u[q * v + vv] * h[q]; }
                logits[vv] = s;
                if s > mx { mx = s; }
                if vv == target[i] as usize { target_logit = s; }
            }
            let mut z = 0.0f32;
            for vv in 0..v { z += (logits[vv] - mx).exp(); }
            let pn = (target_logit - mx).exp() / z;
            let mix = lam[i] * pn + (1.0 - lam[i]) * lookup[i];
            losses[i] = -mix.max(1e-12).ln();
        }
        losses
    };
    let cpu_learned = cpu_losses(&gate);
    let cpu_fixed = cpu_losses(&fixed_gate);
    let cpu_learned_ms = median3(|| { let _ = cpu_losses(&gate); });
    let cpu_fixed_ms = median3(|| { let _ = cpu_losses(&fixed_gate); });

    let eb = storage_buffer(device, "model-E", (v * d * 4) as u64, false);
    let ub = storage_buffer(device, "model-U", (d * v * 4) as u64, false);
    let bb = storage_buffer(device, "model-b", (v * 4) as u64, false);
    let cb = storage_buffer(device, "model-ctx", (n * k * 4) as u64, false);
    let tb = storage_buffer(device, "model-target", (n * 4) as u64, false);
    let lb = storage_buffer(device, "model-lookup", (n * 4) as u64, false);
    let gb = storage_buffer(device, "model-gate", (n * 4) as u64, false);
    let fb = storage_buffer(device, "model-fixed-gate", (n * 4) as u64, false);
    let ob = storage_buffer(device, "model-loss", (n * 4) as u64, true);
    let params = device.create_buffer(&BufferDescriptor {
        label: Some("model-params"),
        size: 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&eb, 0, bytemuck::cast_slice(&e));
    queue.write_buffer(&ub, 0, bytemuck::cast_slice(&u));
    queue.write_buffer(&bb, 0, bytemuck::cast_slice(&b));
    queue.write_buffer(&cb, 0, bytemuck::cast_slice(&ctx));
    queue.write_buffer(&tb, 0, bytemuck::cast_slice(&target));
    queue.write_buffer(&lb, 0, bytemuck::cast_slice(&lookup));
    queue.write_buffer(&gb, 0, bytemuck::cast_slice(&gate));
    queue.write_buffer(&fb, 0, bytemuck::cast_slice(&fixed_gate));
    queue.write_buffer(&params, 0, bytemuck::cast_slice(&[v as u32, d as u32, k as u32, n as u32]));
    let pipe = pipeline_entry(device, "src/model_inference.wgsl", "main");
    let bind_learned = bind_group(device, &pipe, &[(0, &eb), (1, &ub), (2, &bb), (3, &cb), (4, &tb), (5, &lb), (6, &gb), (7, &ob), (8, &params)]);
    let bind_fixed = bind_group(device, &pipe, &[(0, &eb), (1, &ub), (2, &bb), (3, &cb), (4, &tb), (5, &lb), (6, &fb), (7, &ob), (8, &params)]);
    let workgroups = ((n + 255) / 256) as u32;
    let (gpu_learned_ms, _) = timed_dispatches(device, queue, &pipe, &bind_learned, workgroups, 10);
    let gpu_learned = read_f32(device, queue, &ob, n);
    let (gpu_fixed_ms, _) = timed_dispatches(device, queue, &pipe, &bind_fixed, workgroups, 10);
    let gpu_fixed = read_f32(device, queue, &ob, n);
    let err_learned = gpu_learned.iter().zip(cpu_learned.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let err_fixed = gpu_fixed.iter().zip(cpu_fixed.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err_learned < 1e-4 && err_fixed < 1e-4);
    let bits = |losses: &[f32]| losses.iter().sum::<f32>() / n as f32 / std::f32::consts::LN_2;
    println!("model inference V={v} d={d} K={k} N={n}: learned bits={:.4}, fixed31 bits={:.4}, max_err={:.3e}/{:.3e}", bits(&cpu_learned), bits(&cpu_fixed), err_learned, err_fixed);
    println!("  learned: CPU={cpu_learned_ms:.2}ms GPU={gpu_learned_ms:.2}ms speedup={:.1}x ({:.0} ns/token GPU)", cpu_learned_ms / gpu_learned_ms, gpu_learned_ms * 1e6 / n as f64);
    println!("  fixed31: CPU={cpu_fixed_ms:.2}ms GPU={gpu_fixed_ms:.2}ms speedup={:.1}x ({:.0} ns/token GPU)", cpu_fixed_ms / gpu_fixed_ms, gpu_fixed_ms * 1e6 / n as f64);
}

fn gpu_training_bench(device: &Device, queue: &Queue) {
    let fixture = "D:/研究/tmp/gpu_train_model.bin";
    if !std::path::Path::new(fixture).exists() {
        println!("GPU training skipped: run tools/export_gpu_train_fixture.js first");
        return;
    }
    let data = std::fs::read(fixture).unwrap();
    if &data[0..5] != b"UPRT1" { panic!("bad training fixture"); }
    let v = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let d = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let ntr = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
    let nte = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;
    let mut off = 24usize;
    let take_f32 = |buf: &[u8], off: &mut usize, count: usize| -> Vec<f32> {
        let bytes = &buf[*off..*off + count * 4];
        *off += count * 4;
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let take_u8 = |buf: &[u8], off: &mut usize, count: usize| {
        let bytes = buf[*off..*off + count].to_vec();
        *off += count;
        bytes
    };
    let initial_u = take_f32(&data, &mut off, d * v);
    let initial_b = take_f32(&data, &mut off, v);
    let htr = take_f32(&data, &mut off, ntr * d);
    let ttr = take_u8(&data, &mut off, ntr).into_iter().map(|x| x as u32).collect::<Vec<_>>();
    let hte = take_f32(&data, &mut off, nte * d);
    let tte = take_u8(&data, &mut off, nte).into_iter().map(|x| x as u32).collect::<Vec<_>>();
    const EPOCHS: usize = 5;
    const LR: f32 = 0.000005;

    let test_bits = |u: &[f32], b: &[f32]| {
        let mut loss = 0.0f32;
        for n in 0..nte {
            let mut logits = [0.0f32; 48];
            let mut mx = f32::NEG_INFINITY;
            for vv in 0..v {
                let mut s = b[vv];
                for q in 0..d { s += hte[n * d + q] * u[q * v + vv]; }
                logits[vv] = s;
                if s > mx { mx = s; }
            }
            let mut z = 0.0f32;
            for vv in 0..v { z += (logits[vv] - mx).exp(); }
            loss -= ((logits[tte[n] as usize] - mx).exp() / z).max(1e-12).ln();
        }
        loss / nte as f32 / std::f32::consts::LN_2
    };
    let cpu_train = || {
        let mut u = initial_u.clone();
        let mut b = initial_b.clone();
        let mut logits = vec![0.0f32; ntr * v];
        let mut probs = vec![0.0f32; ntr * v];
        let mut gu = vec![0.0f32; d * v];
        let mut gb = vec![0.0f32; v];
        for _ in 0..EPOCHS {
            gu.fill(0.0); gb.fill(0.0);
            for n in 0..ntr {
                let base = n * v;
                let mut mx = f32::NEG_INFINITY;
                for vv in 0..v {
                    let mut s = b[vv];
                    for q in 0..d { s += htr[n * d + q] * u[q * v + vv]; }
                    logits[base + vv] = s;
                    if s > mx { mx = s; }
                }
                let mut z = 0.0f32;
                for vv in 0..v { probs[base + vv] = (logits[base + vv] - mx).exp(); z += probs[base + vv]; }
                for vv in 0..v { probs[base + vv] /= z; }
            }
            for n in 0..ntr {
                for vv in 0..v {
                    let err = probs[n * v + vv] - if ttr[n] == vv as u32 { 1.0 } else { 0.0 };
                    gb[vv] += err;
                    for q in 0..d { gu[q * v + vv] += htr[n * d + q] * err; }
                }
            }
            for i in 0..d * v { u[i] -= LR * gu[i]; }
            for vv in 0..v { b[vv] -= LR * gb[vv]; }
        }
        let bits = test_bits(&u, &b);
        (u, b, bits)
    };
    let (cpu_u, cpu_b, cpu_bits) = cpu_train();
    let cpu_ms = median3(|| { let _ = cpu_train(); });

    let htrb = storage_buffer(device, "train-H", (ntr * d * 4) as u64, false);
    let hteb = storage_buffer(device, "test-H", (nte * d * 4) as u64, false);
    let ttrb = storage_buffer(device, "train-target", (ntr * 4) as u64, false);
    let tteb = storage_buffer(device, "test-target", (nte * 4) as u64, false);
    let ub = storage_buffer(device, "train-U", (d * v * 4) as u64, true);
    let bb = storage_buffer(device, "train-b", (v * 4) as u64, true);
    let logits = storage_buffer(device, "train-logits", (ntr * v * 4) as u64, false);
    let probs = storage_buffer(device, "train-probs", (ntr * v * 4) as u64, true);
    let gub = storage_buffer(device, "train-gradU", (d * v * 4) as u64, true);
    let gbb = storage_buffer(device, "train-gradB", (v * 4) as u64, true);
    let params = device.create_buffer(&BufferDescriptor {
        label: Some("train-params"),
        size: 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&htrb, 0, bytemuck::cast_slice(&htr));
    queue.write_buffer(&hteb, 0, bytemuck::cast_slice(&hte));
    queue.write_buffer(&ttrb, 0, bytemuck::cast_slice(&ttr));
    queue.write_buffer(&tteb, 0, bytemuck::cast_slice(&tte));
    let forward = pipeline_entry(device, "src/train_softmax.wgsl", "forward");
    let softmax = pipeline_entry(device, "src/train_softmax.wgsl", "softmax");
    let grad_u = pipeline_entry(device, "src/train_softmax.wgsl", "grad_u");
    let grad_b = pipeline_entry(device, "src/train_softmax.wgsl", "grad_b");
    let update = pipeline_entry(device, "src/train_softmax.wgsl", "update");
    let bt = bind_group(device, &forward, &[(0, &htrb), (2, &ub), (3, &bb), (4, &logits), (8, &params)]);
    let bte = bind_group(device, &forward, &[(0, &hteb), (2, &ub), (3, &bb), (4, &logits), (8, &params)]);
    let bs = bind_group(device, &softmax, &[(4, &logits), (5, &probs), (8, &params)]);
    let bgu = bind_group(device, &grad_u, &[(0, &htrb), (1, &ttrb), (5, &probs), (6, &gub), (8, &params)]);
    let bgb = bind_group(device, &grad_b, &[(1, &ttrb), (5, &probs), (7, &gbb), (8, &params)]);
    let bup = bind_group(device, &update, &[(2, &ub), (3, &bb), (6, &gub), (7, &gbb), (8, &params)]);
    let zeros_u = vec![0.0f32; d * v];
    let zeros_b = vec![0.0f32; v];
    let gpu_train_once = || {
        queue.write_buffer(&ub, 0, bytemuck::cast_slice(&initial_u));
        queue.write_buffer(&bb, 0, bytemuck::cast_slice(&initial_b));
        queue.write_buffer(&params, 0, bytemuck::cast_slice(&[v as u32, d as u32, ntr as u32, LR.to_bits()]));
        let t = Instant::now();
        for _ in 0..EPOCHS {
            queue.write_buffer(&gub, 0, bytemuck::cast_slice(&zeros_u));
            queue.write_buffer(&gbb, 0, bytemuck::cast_slice(&zeros_b));
            let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&forward); pass.set_bind_group(0, &bt, &[]); dispatch_2d(&mut pass, (ntr * v) as u32);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&softmax); pass.set_bind_group(0, &bs, &[]); pass.dispatch_workgroups(ntr.min(65535) as u32, ((ntr + 65534) / 65535) as u32, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&grad_u); pass.set_bind_group(0, &bgu, &[]); pass.dispatch_workgroups(((d * v + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&grad_b); pass.set_bind_group(0, &bgb, &[]); pass.dispatch_workgroups(((v + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&update); pass.set_bind_group(0, &bup, &[]); pass.dispatch_workgroups(((d * v + v + 255) / 256) as u32, 1, 1);
            }
            queue.submit(std::iter::once(encoder.finish()));
            device.poll(Maintain::Wait);
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        queue.write_buffer(&params, 0, bytemuck::cast_slice(&[v as u32, d as u32, nte as u32, LR.to_bits()]));
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&forward); pass.set_bind_group(0, &bte, &[]); dispatch_2d(&mut pass, (nte * v) as u32);
        }
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&softmax); pass.set_bind_group(0, &bs, &[]); pass.dispatch_workgroups(nte as u32, 1, 1);
        }
        queue.submit(std::iter::once(encoder.finish()));
        device.poll(Maintain::Wait);
        let probs = read_f32(device, queue, &probs, nte * v);
        let mut loss = 0.0f32;
        for n in 0..nte { loss -= probs[n * v + tte[n] as usize].max(1e-12).ln(); }
        let bits = loss / nte as f32 / std::f32::consts::LN_2;
        let u = read_f32(device, queue, &ub, d * v);
        let b = read_f32(device, queue, &bb, v);
        (u, b, bits, ms)
    };
    let (gpu_u, gpu_b, gpu_bits, gpu_ms) = gpu_train_once();
    let uerr = gpu_u.iter().zip(cpu_u.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let berr = gpu_b.iter().zip(cpu_b.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("GPU training V={v} d={d} Ntr={ntr} Nte={nte} epochs={EPOCHS} lr={LR}: CPU bits={cpu_bits:.4}, GPU bits={gpu_bits:.4}, Uerr={uerr:.3e}, berr={berr:.3e}");
    println!("  training wall-clock: CPU={cpu_ms:.1}ms, GPU={gpu_ms:.1}ms, speedup={:.2}x", cpu_ms / gpu_ms);
    assert!((cpu_bits - gpu_bits).abs() < 0.01 && uerr < 0.05 && berr < 0.05);
}

fn gpu_joint_training_bench(device: &Device, queue: &Queue) {
    let fixture = "D:/研究/tmp/gpu_joint_model.bin";
    if !std::path::Path::new(fixture).exists() {
        println!("GPU joint training skipped: run tools/export_gpu_joint_fixture.js first");
        return;
    }
    let data = std::fs::read(fixture).unwrap();
    if &data[0..5] != b"UPRT2" { panic!("bad joint fixture"); }
    let v = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let d = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let k = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
    let ntr = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;
    let nte = u32::from_le_bytes(data[24..28].try_into().unwrap()) as usize;
    let mut off = 28usize;
    let take_f32 = |buf: &[u8], off: &mut usize, count: usize| -> Vec<f32> {
        let bytes = &buf[*off..*off + count * 4];
        *off += count * 4;
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let take_u8 = |buf: &[u8], off: &mut usize, count: usize| {
        let bytes = buf[*off..*off + count].to_vec();
        *off += count;
        bytes
    };
    let initial_e = take_f32(&data, &mut off, v * d);
    let initial_u = take_f32(&data, &mut off, d * v);
    let initial_b = take_f32(&data, &mut off, v);
    let ctr = take_u8(&data, &mut off, ntr * k).into_iter().map(|x| x as u32).collect::<Vec<_>>();
    let ttr = take_u8(&data, &mut off, ntr).into_iter().map(|x| x as u32).collect::<Vec<_>>();
    let cte = take_u8(&data, &mut off, nte * k).into_iter().map(|x| x as u32).collect::<Vec<_>>();
    let tte = take_u8(&data, &mut off, nte).into_iter().map(|x| x as u32).collect::<Vec<_>>();
    const EPOCHS: usize = 5;
    const LR: f32 = 0.000005;

    let cpu_forward = |e: &[f32], u: &[f32], b: &[f32], ctx: &[u32], target: &[u32], n: usize, need_grad: bool| {
        let mut h = vec![0.0f32; n * d];
        let mut probs = vec![0.0f32; n * v];
        let mut gh = vec![0.0f32; n * d];
        for i in 0..n {
            for j in 0..k {
                let c = ctx[i * k + j] as usize;
                for q in 0..d { h[i * d + q] += e[c * d + q]; }
            }
            let base = i * v;
            let mut mx = f32::NEG_INFINITY;
            for vv in 0..v {
                let mut s = b[vv];
                for q in 0..d { s += h[i * d + q] * u[q * v + vv]; }
                probs[base + vv] = s;
                if s > mx { mx = s; }
            }
            let mut z = 0.0f32;
            for vv in 0..v { probs[base + vv] = (probs[base + vv] - mx).exp(); z += probs[base + vv]; }
            for vv in 0..v { probs[base + vv] /= z; }
            if need_grad {
                for q in 0..d {
                    let mut acc = 0.0f32;
                    for vv in 0..v {
                        let err = probs[base + vv] - if target[i] == vv as u32 { 1.0 } else { 0.0 };
                        acc += err * u[q * v + vv];
                    }
                    gh[i * d + q] = acc;
                }
            }
        }
        (h, probs, gh)
    };
    let cpu_train = || {
        let mut e = initial_e.clone();
        let mut u = initial_u.clone();
        let mut b = initial_b.clone();
        for _ in 0..EPOCHS {
            let (h, probs, gh) = cpu_forward(&e, &u, &b, &ctr, &ttr, ntr, true);
            let mut gu = vec![0.0f32; d * v];
            let mut gb = vec![0.0f32; v];
            let mut ge = vec![0.0f32; v * d];
            for i in 0..ntr {
                for vv in 0..v {
                    let err = probs[i * v + vv] - if ttr[i] == vv as u32 { 1.0 } else { 0.0 };
                    gb[vv] += err;
                    for q in 0..d { gu[q * v + vv] += h[i * d + q] * err; }
                }
                for j in 0..k {
                    let c = ctr[i * k + j] as usize;
                    for q in 0..d { ge[c * d + q] += gh[i * d + q]; }
                }
            }
            for i in 0..v * d { e[i] -= LR * ge[i]; }
            for i in 0..d * v { u[i] -= LR * gu[i]; }
            for vv in 0..v { b[vv] -= LR * gb[vv]; }
        }
        let (_, probs, _) = cpu_forward(&e, &u, &b, &cte, &tte, nte, false);
        let mut loss = 0.0f32;
        for i in 0..nte { loss -= probs[i * v + tte[i] as usize].max(1e-12).ln(); }
        (e, u, b, loss / nte as f32 / std::f32::consts::LN_2)
    };
    const ADAM_LR: f32 = 0.005;
    const ADAM_B1: f32 = 0.9;
    const ADAM_B2: f32 = 0.999;
    const ADAM_EPS: f32 = 1e-8;
    let cpu_adam_train = || {
        let mut e = initial_e.clone();
        let mut u = initial_u.clone();
        let mut b = initial_b.clone();
        let mut me = vec![0.0f32; v * d];
        let mut ve = vec![0.0f32; v * d];
        let mut mu = vec![0.0f32; d * v];
        let mut vu = vec![0.0f32; d * v];
        let mut mb = vec![0.0f32; v];
        let mut vb = vec![0.0f32; v];
        let adam = |param: &mut [f32], grad: &[f32], m: &mut [f32], vv: &mut [f32], t: usize| {
            let corr1 = 1.0 - ADAM_B1.powi(t as i32);
            let corr2 = 1.0 - ADAM_B2.powi(t as i32);
            for i in 0..param.len() {
                m[i] = ADAM_B1 * m[i] + (1.0 - ADAM_B1) * grad[i];
                vv[i] = ADAM_B2 * vv[i] + (1.0 - ADAM_B2) * grad[i] * grad[i];
                param[i] -= ADAM_LR * (m[i] / corr1) / ((vv[i] / corr2).sqrt() + ADAM_EPS);
            }
        };
        for epoch in 1..=EPOCHS {
            let (h, probs, gh) = cpu_forward(&e, &u, &b, &ctr, &ttr, ntr, true);
            let mut gu = vec![0.0f32; d * v];
            let mut gb = vec![0.0f32; v];
            let mut ge = vec![0.0f32; v * d];
            for i in 0..ntr {
                for vv in 0..v {
                    let err = probs[i * v + vv] - if ttr[i] == vv as u32 { 1.0 } else { 0.0 };
                    gb[vv] += err;
                    for q in 0..d { gu[q * v + vv] += h[i * d + q] * err; }
                }
                for j in 0..k {
                    let c = ctr[i * k + j] as usize;
                    for q in 0..d { ge[c * d + q] += gh[i * d + q]; }
                }
            }
            adam(&mut e, &ge, &mut me, &mut ve, epoch);
            adam(&mut u, &gu, &mut mu, &mut vu, epoch);
            adam(&mut b, &gb, &mut mb, &mut vb, epoch);
        }
        let (_, probs, _) = cpu_forward(&e, &u, &b, &cte, &tte, nte, false);
        let mut loss = 0.0f32;
        for i in 0..nte { loss -= probs[i * v + tte[i] as usize].max(1e-12).ln(); }
        (e, u, b, loss / nte as f32 / std::f32::consts::LN_2)
    };
    let (cpu_e, cpu_u, cpu_b, cpu_bits) = cpu_train();
    let cpu_ms = median3(|| { let _ = cpu_train(); });
    let (cpu_ae, cpu_au, cpu_ab, cpu_abits) = cpu_adam_train();
    let cpu_adam_ms = median3(|| { let _ = cpu_adam_train(); });

    let eb = storage_buffer(device, "joint-E", (v * d * 4) as u64, true);
    let ub = storage_buffer(device, "joint-U", (d * v * 4) as u64, true);
    let bb = storage_buffer(device, "joint-b", (v * 4) as u64, true);
    let cbtr = storage_buffer(device, "joint-ctx-train", (ntr * k * 4) as u64, false);
    let cbte = storage_buffer(device, "joint-ctx-test", (nte * k * 4) as u64, false);
    let tbtr = storage_buffer(device, "joint-target-train", (ntr * 4) as u64, false);
    let tbte = storage_buffer(device, "joint-target-test", (nte * 4) as u64, false);
    let hb = storage_buffer(device, "joint-H", (ntr * d * 4) as u64, false);
    let logits = storage_buffer(device, "joint-logits", (ntr * v * 4) as u64, false);
    let probs = storage_buffer(device, "joint-probs", (ntr * v * 4) as u64, true);
    let gub = storage_buffer(device, "joint-gradU", (d * v * 4) as u64, false);
    let gbb = storage_buffer(device, "joint-gradB", (v * 4) as u64, false);
    let ghb = storage_buffer(device, "joint-gradH", (ntr * d * 4) as u64, false);
    let geb = storage_buffer(device, "joint-gradE", (v * d * 4) as u64, false);
    let meb = storage_buffer(device, "joint-mE", (v * d * 4) as u64, false);
    let veb = storage_buffer(device, "joint-vE", (v * d * 4) as u64, false);
    let mub = storage_buffer(device, "joint-mU", (d * v * 4) as u64, false);
    let vub = storage_buffer(device, "joint-vU", (d * v * 4) as u64, false);
    let mbb = storage_buffer(device, "joint-mB", (v * 4) as u64, false);
    let vbb = storage_buffer(device, "joint-vB", (v * 4) as u64, false);
    let params = device.create_buffer(&BufferDescriptor {
        label: Some("joint-params"),
        size: 32,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&eb, 0, bytemuck::cast_slice(&initial_e));
    queue.write_buffer(&ub, 0, bytemuck::cast_slice(&initial_u));
    queue.write_buffer(&bb, 0, bytemuck::cast_slice(&initial_b));
    queue.write_buffer(&cbtr, 0, bytemuck::cast_slice(&ctr));
    queue.write_buffer(&cbte, 0, bytemuck::cast_slice(&cte));
    queue.write_buffer(&tbtr, 0, bytemuck::cast_slice(&ttr));
    queue.write_buffer(&tbte, 0, bytemuck::cast_slice(&tte));
    let context = pipeline_entry(device, "src/train_joint.wgsl", "build_context");
    let forward = pipeline_entry(device, "src/train_joint.wgsl", "forward");
    let softmax = pipeline_entry(device, "src/train_joint.wgsl", "softmax");
    let grad_u = pipeline_entry(device, "src/train_joint.wgsl", "grad_u");
    let grad_b = pipeline_entry(device, "src/train_joint.wgsl", "grad_b");
    let grad_h = pipeline_entry(device, "src/train_joint.wgsl", "grad_h");
    let grad_e = pipeline_entry(device, "src/train_joint.wgsl", "grad_e");
    let update = pipeline_entry(device, "src/train_joint.wgsl", "update");
    let adam_update = pipeline_entry(device, "src/train_joint.wgsl", "adam_update");
    let bc_tr = bind_group(device, &context, &[(0, &eb), (3, &cbtr), (5, &hb), (12, &params)]);
    let bc_te = bind_group(device, &context, &[(0, &eb), (3, &cbte), (5, &hb), (12, &params)]);
    let bf = bind_group(device, &forward, &[(1, &ub), (2, &bb), (5, &hb), (6, &logits), (12, &params)]);
    let bs = bind_group(device, &softmax, &[(6, &logits), (7, &probs), (12, &params)]);
    let bgu = bind_group(device, &grad_u, &[(4, &tbtr), (5, &hb), (7, &probs), (8, &gub), (12, &params)]);
    let bgb = bind_group(device, &grad_b, &[(4, &tbtr), (7, &probs), (9, &gbb), (12, &params)]);
    let bgh = bind_group(device, &grad_h, &[(1, &ub), (4, &tbtr), (7, &probs), (10, &ghb), (12, &params)]);
    let bge = bind_group(device, &grad_e, &[(3, &cbtr), (10, &ghb), (11, &geb), (12, &params)]);
    let bup = bind_group(device, &update, &[(0, &eb), (1, &ub), (2, &bb), (8, &gub), (9, &gbb), (11, &geb), (12, &params)]);
    let badam = bind_group(device, &adam_update, &[(0, &eb), (1, &ub), (2, &bb), (8, &gub), (9, &gbb), (11, &geb), (12, &params), (13, &meb), (14, &veb), (15, &mub), (16, &vub), (17, &mbb), (18, &vbb)]);
    let zeros_e = vec![0.0f32; v * d];
    let zeros_u = vec![0.0f32; d * v];
    let zeros_b = vec![0.0f32; v];
    let gpu_train_once = |use_adam: bool| {
        queue.write_buffer(&eb, 0, bytemuck::cast_slice(&initial_e));
        queue.write_buffer(&ub, 0, bytemuck::cast_slice(&initial_u));
        queue.write_buffer(&bb, 0, bytemuck::cast_slice(&initial_b));
        if use_adam {
            queue.write_buffer(&meb, 0, bytemuck::cast_slice(&zeros_e));
            queue.write_buffer(&veb, 0, bytemuck::cast_slice(&zeros_e));
            queue.write_buffer(&mub, 0, bytemuck::cast_slice(&zeros_u));
            queue.write_buffer(&vub, 0, bytemuck::cast_slice(&zeros_u));
            queue.write_buffer(&mbb, 0, bytemuck::cast_slice(&zeros_b));
            queue.write_buffer(&vbb, 0, bytemuck::cast_slice(&zeros_b));
        }
        queue.write_buffer(&params, 0, bytemuck::cast_slice(&[v as u32, d as u32, k as u32, ntr as u32, LR.to_bits(), 0, 0, 0]));
        let t = Instant::now();
        for epoch in 1..=EPOCHS {
            if use_adam {
                queue.write_buffer(&params, 0, bytemuck::cast_slice(&[v as u32, d as u32, k as u32, ntr as u32, ADAM_LR.to_bits(), ADAM_B1.to_bits(), ADAM_B2.to_bits(), epoch as u32]));
            }
            queue.write_buffer(&gub, 0, bytemuck::cast_slice(&zeros_u));
            queue.write_buffer(&gbb, 0, bytemuck::cast_slice(&zeros_b));
            queue.write_buffer(&geb, 0, bytemuck::cast_slice(&zeros_e));
            let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&context); pass.set_bind_group(0, &bc_tr, &[]); pass.dispatch_workgroups(((ntr * d + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&forward); pass.set_bind_group(0, &bf, &[]); dispatch_2d(&mut pass, (ntr * v) as u32);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&softmax); pass.set_bind_group(0, &bs, &[]); pass.dispatch_workgroups(ntr.min(65535) as u32, ((ntr + 65534) / 65535) as u32, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&grad_u); pass.set_bind_group(0, &bgu, &[]); pass.dispatch_workgroups(((d * v + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&grad_b); pass.set_bind_group(0, &bgb, &[]); pass.dispatch_workgroups(((v + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&grad_h); pass.set_bind_group(0, &bgh, &[]); pass.dispatch_workgroups(((ntr * d + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&grad_e); pass.set_bind_group(0, &bge, &[]); pass.dispatch_workgroups(((v * d + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                if use_adam {
                    pass.set_pipeline(&adam_update); pass.set_bind_group(0, &badam, &[]);
                } else {
                    pass.set_pipeline(&update); pass.set_bind_group(0, &bup, &[]);
                }
                pass.dispatch_workgroups(((v * d + d * v + v + 255) / 256) as u32, 1, 1);
            }
            queue.submit(std::iter::once(encoder.finish()));
            device.poll(Maintain::Wait);
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        queue.write_buffer(&params, 0, bytemuck::cast_slice(&[v as u32, d as u32, k as u32, nte as u32, LR.to_bits(), 0, 0, 0]));
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&context); pass.set_bind_group(0, &bc_te, &[]); pass.dispatch_workgroups(((nte * d + 255) / 256) as u32, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&forward); pass.set_bind_group(0, &bf, &[]); dispatch_2d(&mut pass, (nte * v) as u32);
        }
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&softmax); pass.set_bind_group(0, &bs, &[]); pass.dispatch_workgroups(nte as u32, 1, 1);
        }
        queue.submit(std::iter::once(encoder.finish()));
        device.poll(Maintain::Wait);
        let probs = read_f32(device, queue, &probs, nte * v);
        let mut loss = 0.0f32;
        for i in 0..nte { loss -= probs[i * v + tte[i] as usize].max(1e-12).ln(); }
        let bits = loss / nte as f32 / std::f32::consts::LN_2;
        let e = read_f32(device, queue, &eb, v * d);
        let u = read_f32(device, queue, &ub, d * v);
        let b = read_f32(device, queue, &bb, v);
        (e, u, b, bits, ms)
    };
    let (gpu_e, gpu_u, gpu_b, gpu_bits, gpu_ms) = gpu_train_once(false);
    let eerr = gpu_e.iter().zip(cpu_e.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let uerr = gpu_u.iter().zip(cpu_u.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let berr = gpu_b.iter().zip(cpu_b.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("GPU joint SGD V={v} d={d} K={k} Ntr={ntr} Nte={nte} epochs={EPOCHS} lr={LR}: CPU bits={cpu_bits:.4}, GPU bits={gpu_bits:.4}, Eerr={eerr:.3e}, Uerr={uerr:.3e}, berr={berr:.3e}");
    println!("  SGD wall-clock: CPU={cpu_ms:.1}ms, GPU={gpu_ms:.1}ms, speedup={:.2}x", cpu_ms / gpu_ms);
    assert!((cpu_bits - gpu_bits).abs() < 0.01 && eerr < 0.05 && uerr < 0.05 && berr < 0.05);

    let (gpu_ae, gpu_au, gpu_ab, gpu_abits, gpu_adam_ms) = gpu_train_once(true);
    let aerr = gpu_ae.iter().zip(cpu_ae.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let auerr = gpu_au.iter().zip(cpu_au.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let aberr = gpu_ab.iter().zip(cpu_ab.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("GPU joint Adam V={v} d={d} K={k} Ntr={ntr} Nte={nte} epochs={EPOCHS} lr={ADAM_LR}: CPU bits={cpu_abits:.4}, GPU bits={gpu_abits:.4}, Eerr={aerr:.3e}, Uerr={auerr:.3e}, berr={aberr:.3e}");
    println!("  Adam wall-clock: CPU={cpu_adam_ms:.1}ms, GPU={gpu_adam_ms:.1}ms, speedup={:.2}x", cpu_adam_ms / gpu_adam_ms);
    assert!((cpu_abits - gpu_abits).abs() < 0.01 && aerr < 0.05 && auerr < 0.05 && aberr < 0.05);
}

fn gpu_gate_training_bench(device: &Device, queue: &Queue) {
    let fixture = std::env::var("GPU_GATE_FIXTURE").unwrap_or_else(|_| "D:/研究/tmp/gpu_gate_model.bin".to_string());
    if !std::path::Path::new(&fixture).exists() {
        println!("GPU gate training skipped: run tools/export_gpu_gate_fixture.js first");
        return;
    }
    let data = std::fs::read(fixture).unwrap();
    if &data[0..5] != b"UPRG1" { panic!("bad gate fixture"); }
    let v = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let d = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let k = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
    let ntr = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;
    let nte = u32::from_le_bytes(data[24..28].try_into().unwrap()) as usize;
    let mut off = 32usize;
    let take_f32 = |buf: &[u8], off: &mut usize, count: usize| -> Vec<f32> {
        let bytes = &buf[*off..*off + count * 4];
        *off += count * 4;
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let take_u8 = |buf: &[u8], off: &mut usize, count: usize| {
        let bytes = buf[*off..*off + count].to_vec();
        *off += count;
        bytes
    };
    let initial_e = take_f32(&data, &mut off, v * d);
    let initial_u = take_f32(&data, &mut off, d * v);
    let initial_b = take_f32(&data, &mut off, v);
    let initial_w = take_f32(&data, &mut off, 9);
    let mean = take_f32(&data, &mut off, 9);
    let std = take_f32(&data, &mut off, 9);
    let ctr = take_u8(&data, &mut off, ntr * k).into_iter().map(|x| x as u32).collect::<Vec<_>>();
    let ttr = take_u8(&data, &mut off, ntr).into_iter().map(|x| x as u32).collect::<Vec<_>>();
    let pltr = take_f32(&data, &mut off, ntr);
    let ftr = take_f32(&data, &mut off, ntr * 4);
    let cte = take_u8(&data, &mut off, nte * k).into_iter().map(|x| x as u32).collect::<Vec<_>>();
    let tte = take_u8(&data, &mut off, nte).into_iter().map(|x| x as u32).collect::<Vec<_>>();
    let plte = take_f32(&data, &mut off, nte);
    let fte = take_f32(&data, &mut off, nte * 4);
    const EPOCHS: usize = 5;
    let lr = std::env::var("GPU_GATE_LR").ok().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.000005);
    let gate_lr = std::env::var("GPU_GATE_W_LR").ok().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.000001);

    let cpu_forward = |e: &[f32], u: &[f32], b: &[f32], w: &[f32], ctx: &[u32], target: &[u32], pl: &[f32], lf: &[f32], n: usize, need_grad: bool| {
        let mut h = vec![0.0f32; n * d];
        let mut probs = vec![0.0f32; n * v];
        let mut dlogits = vec![0.0f32; n * v];
        let mut pmix = vec![0.0f32; n];
        let mut gh = vec![0.0f32; n * d];
        for i in 0..n {
            for j in 0..k {
                let c = ctx[i * k + j] as usize;
                for q in 0..d { h[i * d + q] += e[c * d + q]; }
            }
            let base = i * v;
            let mut mx = f32::NEG_INFINITY;
            for vv in 0..v {
                let mut s = b[vv];
                for q in 0..d { s += h[i * d + q] * u[q * v + vv]; }
                probs[base + vv] = s;
                if s > mx { mx = s; }
            }
            let mut z = 0.0f32;
            for vv in 0..v { probs[base + vv] = (probs[base + vv] - mx).exp(); z += probs[base + vv]; }
            for vv in 0..v { probs[base + vv] /= z; }
            let mut hn = 0.0f32;
            let mut mn = 0.0f32;
            for vv in 0..v {
                let pv = probs[base + vv];
                hn -= pv * pv.max(1e-12).ln();
                mn = mn.max(pv);
            }
            let hl = lf[i * 4];
            let ml = lf[i * 4 + 1];
            let lr = lf[i * 4 + 2];
            let unk = lf[i * 4 + 3];
            let raw = [1.0f32, hn, hl, mn, ml, hn - hl, mn - ml, lr, unk];
            let mut feat = [0.0f32; 9];
            let mut logit = 0.0f32;
            for j in 0..9 {
                feat[j] = if j == 0 { 1.0 } else { (raw[j] - mean[j]) / std[j] };
                logit += w[j] * feat[j];
            }
            let lam = 1.0 / (1.0 + (-logit).exp());
            let pnt = probs[base + target[i] as usize];
            pmix[i] = lam * pnt + (1.0 - lam) * pl[i];
            if need_grad {
                for vv in 0..v {
                    let onehot = if target[i] == vv as u32 { 1.0 } else { 0.0 };
                    dlogits[base + vv] = lam / pmix[i].max(1e-12) * pnt * (probs[base + vv] - onehot);
                }
                for q in 0..d {
                    let mut acc = 0.0f32;
                    for vv in 0..v { acc += dlogits[base + vv] * u[q * v + vv]; }
                    gh[i * d + q] = acc;
                }
            }
        }
        (h, probs, dlogits, pmix, gh)
    };
    let cpu_train = || {
        let mut e = initial_e.clone();
        let mut u = initial_u.clone();
        let mut b = initial_b.clone();
        let mut w = initial_w.clone();
        for _ in 0..EPOCHS {
            let (h, probs, dlogits, pmix, gh) = cpu_forward(&e, &u, &b, &w, &ctr, &ttr, &pltr, &ftr, ntr, true);
            let mut gu = vec![0.0f32; d * v];
            let mut gb = vec![0.0f32; v];
            let mut ge = vec![0.0f32; v * d];
            let mut gw = vec![0.0f32; 9];
            for i in 0..ntr {
                for vv in 0..v {
                    gb[vv] += dlogits[i * v + vv];
                    for q in 0..d { gu[q * v + vv] += h[i * d + q] * dlogits[i * v + vv]; }
                }
                for j in 0..k {
                    let c = ctr[i * k + j] as usize;
                    for q in 0..d { ge[c * d + q] += gh[i * d + q]; }
                }
                let mut hn = 0.0f32;
                let mut mn = 0.0f32;
                for vv in 0..v {
                    let pv = probs[i * v + vv];
                    hn -= pv * pv.max(1e-12).ln();
                    mn = mn.max(pv);
                }
                let hl = ftr[i * 4];
                let ml = ftr[i * 4 + 1];
                let lr = ftr[i * 4 + 2];
                let unk = ftr[i * 4 + 3];
                let raw = [1.0f32, hn, hl, mn, ml, hn - hl, mn - ml, lr, unk];
                let mut feat = [0.0f32; 9];
                let mut logit = 0.0f32;
                for j in 0..9 {
                    feat[j] = if j == 0 { 1.0 } else { (raw[j] - mean[j]) / std[j] };
                    logit += w[j] * feat[j];
                }
                let lam = 1.0 / (1.0 + (-logit).exp());
                let pnt = probs[i * v + ttr[i] as usize];
                let dz = -(pnt - pltr[i]) / pmix[i].max(1e-12) * lam * (1.0 - lam) + 0.002 * logit;
                for j in 0..9 { gw[j] += dz * feat[j]; }
            }
            for i in 0..v * d { e[i] -= lr * ge[i]; }
            for i in 0..d * v { u[i] -= lr * gu[i]; }
            for vv in 0..v { b[vv] -= lr * gb[vv]; }
            for j in 0..9 { w[j] -= gate_lr * gw[j]; }
        }
        let (_, _, _, pmix, _) = cpu_forward(&e, &u, &b, &w, &cte, &tte, &plte, &fte, nte, false);
        let mut loss = 0.0f32;
        for i in 0..nte { loss -= pmix[i].max(1e-12).ln(); }
        (e, u, b, w, loss / nte as f32 / std::f32::consts::LN_2)
    };
    let training_bits = |e: &[f32], u: &[f32], b: &[f32], w: &[f32]| {
        let (_, _, _, pmix, _) = cpu_forward(e, u, b, w, &ctr, &ttr, &pltr, &ftr, ntr, false);
        let mut loss = 0.0f32;
        for p in pmix { loss -= p.max(1e-12).ln(); }
        loss / ntr as f32 / std::f32::consts::LN_2
    };
    let initial_train_bits = training_bits(&initial_e, &initial_u, &initial_b, &initial_w);
    let (cpu_e, cpu_u, cpu_b, cpu_w, cpu_bits) = cpu_train();
    let final_train_bits = training_bits(&cpu_e, &cpu_u, &cpu_b, &cpu_w);
    let cpu_ms = median3(|| { let _ = cpu_train(); });

    let eb = storage_buffer(device, "gate-E", (v * d * 4) as u64, true);
    let ub = storage_buffer(device, "gate-U", (d * v * 4) as u64, true);
    let bb = storage_buffer(device, "gate-b", (v * 4) as u64, true);
    let wb = storage_buffer(device, "gate-W", (9 * 4) as u64, true);
    let cbtr = storage_buffer(device, "gate-ctx-train", (ntr * k * 4) as u64, false);
    let cbte = storage_buffer(device, "gate-ctx-test", (nte * k * 4) as u64, false);
    let tbtr = storage_buffer(device, "gate-target-train", (ntr * 4) as u64, false);
    let tbte = storage_buffer(device, "gate-target-test", (nte * 4) as u64, false);
    let hb = storage_buffer(device, "gate-H", (ntr * d * 4) as u64, false);
    let logits = storage_buffer(device, "gate-logits", (ntr * v * 4) as u64, false);
    let probs = storage_buffer(device, "gate-probs", (ntr * v * 4) as u64, false);
    let dlogits = storage_buffer(device, "gate-dlogits", (ntr * v * 4) as u64, false);
    let gate = storage_buffer(device, "gate-lambda", (ntr * 4) as u64, true);
    let pmix = storage_buffer(device, "gate-pmix", (ntr * 4) as u64, true);
    let pltrb = storage_buffer(device, "gate-lookup-train", (ntr * 4) as u64, false);
    let plteb = storage_buffer(device, "gate-lookup-test", (nte * 4) as u64, false);
    let ftrb = storage_buffer(device, "gate-feat-train", (ntr * 4 * 4) as u64, false);
    let fteb = storage_buffer(device, "gate-feat-test", (nte * 4 * 4) as u64, false);
    let meanb = storage_buffer(device, "gate-mean", (9 * 4) as u64, false);
    let stdb = storage_buffer(device, "gate-std", (9 * 4) as u64, false);
    let gub = storage_buffer(device, "gate-gradU", (d * v * 4) as u64, false);
    let gbb = storage_buffer(device, "gate-gradB", (v * 4) as u64, false);
    let ghb = storage_buffer(device, "gate-gradH", (ntr * d * 4) as u64, false);
    let geb = storage_buffer(device, "gate-gradE", (v * d * 4) as u64, false);
    let gwb = storage_buffer(device, "gate-gradW", (9 * 4) as u64, false);
    let gate_feat = storage_buffer(device, "gate-computed-feat", (ntr.max(nte) * 9 * 4) as u64, false);
    let gate_dz = storage_buffer(device, "gate-computed-dz", (ntr.max(nte) * 4) as u64, false);
    let params = device.create_buffer(&BufferDescriptor {
        label: Some("gate-params"),
        size: 32,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&eb, 0, bytemuck::cast_slice(&initial_e));
    queue.write_buffer(&ub, 0, bytemuck::cast_slice(&initial_u));
    queue.write_buffer(&bb, 0, bytemuck::cast_slice(&initial_b));
    queue.write_buffer(&wb, 0, bytemuck::cast_slice(&initial_w));
    queue.write_buffer(&cbtr, 0, bytemuck::cast_slice(&ctr));
    queue.write_buffer(&cbte, 0, bytemuck::cast_slice(&cte));
    queue.write_buffer(&tbtr, 0, bytemuck::cast_slice(&ttr));
    queue.write_buffer(&tbte, 0, bytemuck::cast_slice(&tte));
    queue.write_buffer(&pltrb, 0, bytemuck::cast_slice(&pltr));
    queue.write_buffer(&plteb, 0, bytemuck::cast_slice(&plte));
    queue.write_buffer(&ftrb, 0, bytemuck::cast_slice(&ftr));
    queue.write_buffer(&fteb, 0, bytemuck::cast_slice(&fte));
    queue.write_buffer(&meanb, 0, bytemuck::cast_slice(&mean));
    queue.write_buffer(&stdb, 0, bytemuck::cast_slice(&std));
    let context = pipeline_entry(device, "src/train_gate.wgsl", "build_context");
    let forward = pipeline_entry(device, "src/train_gate.wgsl", "forward");
    let softmax = pipeline_entry(device, "src/train_gate.wgsl", "softmax");
    let gate_values = pipeline_entry(device, "src/train_gate.wgsl", "gate_values");
    let grad_w = pipeline_entry(device, "src/train_gate.wgsl", "grad_w");
    let dlogits_kernel = pipeline_entry(device, "src/train_gate.wgsl", "dlogits_kernel");
    let grad_u = pipeline_entry(device, "src/train_gate.wgsl", "grad_u");
    let grad_b = pipeline_entry(device, "src/train_gate.wgsl", "grad_b");
    let grad_h = pipeline_entry(device, "src/train_gate.wgsl", "grad_h");
    let grad_e = pipeline_entry(device, "src/train_gate.wgsl", "grad_e");
    let update = pipeline_entry(device, "src/train_gate.wgsl", "update");
    let bc_tr = bind_group(device, &context, &[(0, &eb), (4, &cbtr), (6, &hb), (21, &params)]);
    let bc_te = bind_group(device, &context, &[(0, &eb), (4, &cbte), (6, &hb), (21, &params)]);
    let bf = bind_group(device, &forward, &[(1, &ub), (2, &bb), (6, &hb), (7, &logits), (21, &params)]);
    let bs = bind_group(device, &softmax, &[(7, &logits), (8, &probs), (21, &params)]);
    let bgv_tr = bind_group(device, &gate_values, &[(3, &wb), (5, &tbtr), (8, &probs), (10, &gate), (11, &pmix), (12, &pltrb), (13, &ftrb), (14, &meanb), (15, &stdb), (21, &params), (22, &gate_feat), (23, &gate_dz)]);
    let bgv_te = bind_group(device, &gate_values, &[(3, &wb), (5, &tbte), (8, &probs), (10, &gate), (11, &pmix), (12, &plteb), (13, &fteb), (14, &meanb), (15, &stdb), (21, &params), (22, &gate_feat), (23, &gate_dz)]);
    let bgw = bind_group(device, &grad_w, &[(20, &gwb), (21, &params), (22, &gate_feat), (23, &gate_dz)]);
    let bdl = bind_group(device, &dlogits_kernel, &[(5, &tbtr), (8, &probs), (9, &dlogits), (10, &gate), (11, &pmix), (21, &params)]);
    let bgu = bind_group(device, &grad_u, &[(6, &hb), (9, &dlogits), (16, &gub), (21, &params)]);
    let bgb = bind_group(device, &grad_b, &[(9, &dlogits), (17, &gbb), (21, &params)]);
    let bgh = bind_group(device, &grad_h, &[(1, &ub), (9, &dlogits), (18, &ghb), (21, &params)]);
    let bge = bind_group(device, &grad_e, &[(4, &cbtr), (18, &ghb), (19, &geb), (21, &params)]);
    let bup = bind_group(device, &update, &[(0, &eb), (1, &ub), (2, &bb), (3, &wb), (16, &gub), (17, &gbb), (19, &geb), (20, &gwb), (21, &params)]);
    let gpu_train_once = || {
        queue.write_buffer(&eb, 0, bytemuck::cast_slice(&initial_e));
        queue.write_buffer(&ub, 0, bytemuck::cast_slice(&initial_u));
        queue.write_buffer(&bb, 0, bytemuck::cast_slice(&initial_b));
        queue.write_buffer(&wb, 0, bytemuck::cast_slice(&initial_w));
        queue.write_buffer(&params, 0, bytemuck::cast_slice(&[v as u32, d as u32, k as u32, ntr as u32, lr.to_bits(), gate_lr.to_bits(), 0, 0]));
        let t = Instant::now();
        for _ in 0..EPOCHS {
            let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&context); pass.set_bind_group(0, &bc_tr, &[]); pass.dispatch_workgroups(((ntr * d + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&forward); pass.set_bind_group(0, &bf, &[]); dispatch_2d(&mut pass, (ntr * v) as u32);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&softmax); pass.set_bind_group(0, &bs, &[]); pass.dispatch_workgroups(ntr.min(65535) as u32, ((ntr + 65534) / 65535) as u32, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&gate_values); pass.set_bind_group(0, &bgv_tr, &[]); pass.dispatch_workgroups(((ntr + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&grad_w); pass.set_bind_group(0, &bgw, &[]); pass.dispatch_workgroups(1, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&dlogits_kernel); pass.set_bind_group(0, &bdl, &[]); dispatch_2d(&mut pass, (ntr * v) as u32);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&grad_u); pass.set_bind_group(0, &bgu, &[]); pass.dispatch_workgroups(((d * v + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&grad_b); pass.set_bind_group(0, &bgb, &[]); pass.dispatch_workgroups(((v + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&grad_h); pass.set_bind_group(0, &bgh, &[]); pass.dispatch_workgroups(((ntr * d + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&grad_e); pass.set_bind_group(0, &bge, &[]); pass.dispatch_workgroups(((v * d + 255) / 256) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&update); pass.set_bind_group(0, &bup, &[]); pass.dispatch_workgroups(((v * d + d * v + v + 9 + 255) / 256) as u32, 1, 1);
            }
            queue.submit(std::iter::once(encoder.finish()));
            device.poll(Maintain::Wait);
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        queue.write_buffer(&params, 0, bytemuck::cast_slice(&[v as u32, d as u32, k as u32, nte as u32, lr.to_bits(), gate_lr.to_bits(), 0, 0]));
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&context); pass.set_bind_group(0, &bc_te, &[]); pass.dispatch_workgroups(((nte * d + 255) / 256) as u32, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&forward); pass.set_bind_group(0, &bf, &[]); dispatch_2d(&mut pass, (nte * v) as u32);
        }
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&softmax); pass.set_bind_group(0, &bs, &[]); pass.dispatch_workgroups(nte as u32, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(&gate_values); pass.set_bind_group(0, &bgv_te, &[]); pass.dispatch_workgroups(((nte + 255) / 256) as u32, 1, 1);
        }
        queue.submit(std::iter::once(encoder.finish()));
        device.poll(Maintain::Wait);
        let pm = read_f32(device, queue, &pmix, nte);
        let mut loss = 0.0f32;
        for p in pm { loss -= p.max(1e-12).ln(); }
        let bits = loss / nte as f32 / std::f32::consts::LN_2;
        let e = read_f32(device, queue, &eb, v * d);
        let u = read_f32(device, queue, &ub, d * v);
        let b = read_f32(device, queue, &bb, v);
        let w = read_f32(device, queue, &wb, 9);
        (e, u, b, w, bits, ms)
    };
    let (gpu_e, gpu_u, gpu_b, gpu_w, gpu_bits, gpu_ms) = gpu_train_once();
    let eerr = gpu_e.iter().zip(cpu_e.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let uerr = gpu_u.iter().zip(cpu_u.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let berr = gpu_b.iter().zip(cpu_b.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let werr = gpu_w.iter().zip(cpu_w.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("GPU gate joint training V={v} d={d} K={k} Ntr={ntr} Nte={nte} epochs={EPOCHS} lr={lr} gate_lr={gate_lr}: CPU bits={cpu_bits:.4}, GPU bits={gpu_bits:.4}, train bits={initial_train_bits:.4}->{final_train_bits:.4}, Eerr={eerr:.3e}, Uerr={uerr:.3e}, berr={berr:.3e}, Werr={werr:.3e}");
    println!("  wall-clock: CPU={cpu_ms:.1}ms, GPU={gpu_ms:.1}ms, speedup={:.2}x", cpu_ms / gpu_ms);
    assert!(final_train_bits < initial_train_bits, "gate training must reduce the objective");
    assert!((cpu_bits - gpu_bits).abs() < 0.01 && eerr < 0.05 && uerr < 0.05 && berr < 0.05 && werr < 0.05);
}

fn main() {
    let instance = Instance::new(InstanceDescriptor::default());
    let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions::default()))
        .expect("no compatible GPU adapter");
    let info = adapter.get_info();
    println!(
        "adapter={} | type={:?} | backend={:?} | driver={} {}",
        info.name, info.device_type, info.backend, info.driver, info.driver_info
    );
    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffers_per_shader_stage = 16;
    let (device, queue) = pollster::block_on(adapter.request_device(
        &DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        },
        None,
    ))
    .expect("GPU device request failed");
    if std::env::args().any(|a| a == "--gate-only") {
        gpu_gate_training_bench(&device, &queue);
        return;
    }
    matmul_bench(&device, &queue);
    softmax_bench(&device, &queue);
    softmax_top4_bench(&device, &queue);
    primitives_bench(&device, &queue);
    model_inference_bench(&device, &queue);
    gpu_training_bench(&device, &queue);
    gpu_joint_training_bench(&device, &queue);
    gpu_gate_training_bench(&device, &queue);
}
