//! OGSOV and OGSOX detection benchmarks.
//!
//! Latency covers the whole interleaved-input entry point (`Model::detect`): the one-pass de-interleave into reusable planes plus the
//! model's own kernels. Synthetic canvases are generated before the timed loops.
//!
//! Set `MANGACOLOR_BENCH_MODELS` to the packed model directory before running. Sizes
//! are read from `MANGACOLOR_BENCH_SIZES` (default `256,1024`).

use std::hint::black_box;
use std::path::Path;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

struct Canvas {
    name: String,
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

fn main_config() -> Criterion {
    let output = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/criterion");
    Criterion::default()
        .output_directory(&output)
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(5))
}

fn configured_sizes() -> Vec<usize> {
    let raw = std::env::var("MANGACOLOR_BENCH_SIZES").unwrap_or_else(|_| "256,1024".to_owned());
    let sizes: Vec<_> = raw
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .filter(|&s| s > 17)
        .collect();
    assert!(
        !sizes.is_empty(),
        "MANGACOLOR_BENCH_SIZES must contain comma-separated integers above 17"
    );
    sizes
}

fn solid_gray(size: usize) -> Canvas {
    Canvas {
        name: "solid_gray".into(),
        width: size,
        height: size,
        rgb: [127, 127, 127].repeat(size * size),
    }
}

fn near_gray(size: usize) -> Canvas {
    let mut rgb = Vec::with_capacity(size * size * 3);
    for y in 0..size {
        for x in 0..size {
            let g = ((x * 17 + y * 31) & 0xff) as u8;
            rgb.extend_from_slice(&[g, g.saturating_add(1), g]);
        }
    }
    Canvas {
        name: "near_gray".into(),
        width: size,
        height: size,
        rgb,
    }
}

fn color_gradient(size: usize) -> Canvas {
    let mut rgb = Vec::with_capacity(size * size * 3);
    let den = size.saturating_sub(1).max(1);
    for y in 0..size {
        for x in 0..size {
            rgb.extend_from_slice(&[
                (x * 255 / den) as u8,
                (y * 255 / den) as u8,
                ((x + y) * 255 / (den * 2)) as u8,
            ]);
        }
    }
    Canvas {
        name: "color_gradient".into(),
        width: size,
        height: size,
        rgb,
    }
}

fn manga_with_spot_color(size: usize) -> Canvas {
    let mut rgb = vec![255; size * size * 3];
    let line_step = (size / 32).max(2);
    for y in (0..size).step_by(line_step) {
        for x in 0..size {
            let i = (y * size + x) * 3;
            rgb[i..i + 3].fill(24);
        }
    }
    for y in size / 3..size * 2 / 3 {
        for x in size / 3..size * 2 / 3 {
            let i = (y * size + x) * 3;
            rgb[i..i + 3].copy_from_slice(&[220, 45, 70]);
        }
    }
    Canvas {
        name: "manga_spot_color".into(),
        width: size,
        height: size,
        rgb,
    }
}

fn color_noise(size: usize) -> Canvas {
    let mut state = 0x4d59_5df4_d0f3_3173u64;
    let mut rgb = Vec::with_capacity(size * size * 3);
    for _ in 0..size * size * 3 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        rgb.push(state as u8);
    }
    Canvas {
        name: "color_noise".into(),
        width: size,
        height: size,
        rgb,
    }
}

fn synthetic_canvases(size: usize) -> Vec<Canvas> {
    vec![
        solid_gray(size),
        near_gray(size),
        color_gradient(size),
        manga_with_spot_color(size),
        color_noise(size),
    ]
}

fn bench_model<F>(c: &mut Criterion, model: &str, detect: F)
where
    F: Fn(&[u8], usize, usize) -> f64,
{
    let mut group = c.benchmark_group(format!("synthetic/{model}"));
    for size in configured_sizes() {
        for canvas in synthetic_canvases(size) {
            group.throughput(Throughput::Elements((canvas.width * canvas.height) as u64));
            let id = BenchmarkId::new(
                canvas.name.clone(),
                format!("{}x{}", canvas.width, canvas.height),
            );
            group.bench_with_input(id, &canvas, |b, canvas| {
                b.iter(|| black_box(detect(black_box(&canvas.rgb), canvas.width, canvas.height)));
            });
        }
    }
    group.finish();
}

fn bench_synthetic(c: &mut Criterion) {
    let directory = std::env::var_os("MANGACOLOR_BENCH_MODELS")
        .expect("set MANGACOLOR_BENCH_MODELS to the directory containing the packed models");
    let directory = Path::new(&directory);
    for (name, file) in [
        ("ogsov", "ogsov-v1.mclrpack"),
        ("ogsox", "ogsox-v1.mclrpack"),
        ("ogsox-v2", "ogsox-v2.mclrpack"),
    ] {
        let path = directory.join(file);
        let model = mangacolor::Model::from_file(path).unwrap_or_else(|error| panic!("{error}"));
        bench_model(c, name, |rgb, width, height| {
            match model.detect(rgb, width, height, 3).expect("classify") {
                mangacolor::Prediction::Ogsov(prediction) => f64::from(prediction.score),
                mangacolor::Prediction::Ogsox(prediction) => f64::from(prediction.score),
                mangacolor::Prediction::OgsoxV2(prediction) => f64::from(prediction.score),
            }
        });
    }
}

criterion_group! {
    name = benches;
    config = main_config();
    targets = bench_synthetic
}
criterion_main!(benches);
