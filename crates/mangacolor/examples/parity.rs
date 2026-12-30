//! Parity harness: classify a raw interleaved RGB file and print the answer.
//!
//! Usage: `cargo run -p mangacolor --example parity -- <model.mclrpack> <file.rgb> <width> <height>`
//!
//! The Python references in `../vs-mangacolor/tests/references/` consume BGR;
//! pass the same pixels to both (this side expects RGB, the reference BGR).

use mangacolor::{Model, Prediction};

fn main() {
    let mut args = std::env::args().skip(1);
    let model = Model::from_file(args.next().expect("model file path")).expect("load model");
    let path = args.next().expect("raw file path");
    let width: usize = args.next().expect("width").parse().expect("width");
    let height: usize = args.next().expect("height").parse().expect("height");
    let rgb = std::fs::read(&path).expect("read");
    assert_eq!(rgb.len(), width * height * 3, "file size does not match");

    match model.detect(&rgb, width, height, 3).expect("classify") {
        Prediction::Ogsov(p) => println!(
            "ogsov is_color={} score={:.12} confidence={:.12} fast_gray={}",
            p.is_color, p.score, p.confidence, p.fast_gray
        ),
        Prediction::Ogsox(p) => println!(
            "ogsox is_color={} score={:.12} confidence={:.12} fast_gray={}",
            p.is_color, p.score, p.confidence, p.fast_gray
        ),
        Prediction::OgsoxV2(p) => println!(
            "ogsox-v2 is_color={} score={:.12} confidence={:.12} fast_gray={} tinted_gray={}",
            p.is_color, p.score, p.confidence, p.fast_gray, p.tinted_gray
        ),
    }
}
