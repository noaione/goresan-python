//! Write the OGSOX v2 tile features and fold scores of a raw RGB file to
//! stdout as little-endian float32, for `tools/ogsox_v2_onnx.py`.
//!
//! Usage: `ogsox_v2_features <ogsox-v2.mclrpack> <file.rgb> <width> <height>`

use std::io::Write;

use mangacolor::{Model, ogsox_v2};

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [model, file, width, height] = args.as_slice() else {
        panic!("expected a model, a raw RGB file, its width and its height");
    };
    let Model::OgsoxV2(model) = Model::from_file(model).expect("load model") else {
        panic!("expected an OGSOX v2 pack");
    };
    let rgb = std::fs::read(file).expect("read pixels");
    let (width, height) = (
        width.parse().expect("width"),
        height.parse().expect("height"),
    );
    let features = ogsox_v2::tile_features(&model, &rgb, width, height, 3).expect("features");
    let folds = ogsox_v2::score(&model, &rgb, width, height, 3).expect("score");
    let bytes: Vec<u8> = features
        .as_flattened()
        .iter()
        .chain(&folds)
        .flat_map(|value| value.to_le_bytes())
        .collect();
    std::io::stdout().write_all(&bytes).expect("write");
}
