use coda_matrix_core::fourier_engine::{FourierOpticalEngine, VisualTensor3D};
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array3;
use rand::Rng;

fn bench_fft_inference(c: &mut Criterion) {
    let mut group = c.benchmark_group("fft_optical_inference");

    for size in [16, 32, 64, 128].iter() {
        group.bench_with_input(BenchmarkId::from_parameter(size), size, |b, &size| {
            let mut engine = FourierOpticalEngine::new();
            let prompt = generate_random_visual_tensor(1, size, size);
            let knowledge = generate_random_visual_tensor(1, size, size);
            b.iter(|| {
                black_box(engine.execute_optical_inference(&prompt, &knowledge))
            });
        });
    }
    group.finish();
}

fn bench_spatial_multiply(c: &mut Criterion) {
    let mut group = c.benchmark_group("spatial_matrix_multiply");

    for size in [16, 32, 64, 128].iter() {
        group.bench_with_input(BenchmarkId::from_parameter(size), size, |b, &size| {
            use ndarray::Array2;
            let mut rng = rand::thread_rng();
            let a = Array2::from_shape_fn((size, size), |_| rng.gen_range(-1.0..1.0));
            let b = Array2::from_shape_fn((size, size), |_| rng.gen_range(-1.0..1.0));
            b.iter(|| {
                black_box(FourierOpticalEngine::spatial_matrix_multiply(&a, &b))
            });
        });
    }
    group.finish();
}

fn generate_random_visual_tensor(depth: usize, height: usize, width: usize) -> VisualTensor3D {
    let mut rng = rand::thread_rng();
    let arr = Array3::from_shape_fn((depth, height, width), |_| rng.gen_range(-1.0..1.0));
    VisualTensor3D::from_real_array3(&arr)
}

criterion_group!(benches, bench_fft_inference, bench_spatial_multiply);
criterion_main!(benches);
