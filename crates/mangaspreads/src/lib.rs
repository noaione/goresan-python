//! Detect two-page spreads among consecutive manga/comic pages.
//!
//! The crate works on decoded 8-bit pixels only: callers decode their images
//! and hand over [`PageImage`] buffers (or precomputed [`EdgeFeatures`]).

mod detect;
mod dsp;
mod features;
mod image;
mod resample;
mod score;
mod simd;

pub use detect::{
    DetectOptions, PageFeatures, PageInput, SpreadResult, compute_features, detect_from_features,
    detect_spreads,
};
pub use features::{Band, EDGE_BAND, EdgeFeatures, WORK_H, edge_features};
pub use image::{Channels, Error, PageImage};
pub use score::{
    DetectionParams, SeamScore, apply_distinctiveness, apply_parity_consensus, score_features,
    score_seam, smooth_band,
};
