//! CPU manga colour-page detection: OGSOV and OGSOX.
//!
//! Ported from the `vs-mangacolor` VapourSynth plugin (MIT, noaione), keeping
//! its CPU algorithm core and SIMD kernels and dropping the VapourSynth host,
//! YUV conversion and GPU paths.  The generations answer the same
//! question — *is this a colour page?* — with different models:
//!
//! * [`ogsov`] — a colourfulness histogram, 32 statistics and five MLPs whose
//!   sigmoid probabilities are averaged;
//! * [`ogsox`] — 512² tiling, nine per-tile features and five attention heads
//!   whose signed scalars are summed;
//! * [`ogsox_v2`] — 256² tiling, three convolutional backbones and a five-fold
//!   page head, bracketed by a chroma noise floor and a paper-tint check.
//!
//! The core is host-free: frames reach it as an [`rgb::RgbView`] (three plane
//! rows, explicit strides) or through the interleaved-RGB/RGBA helpers below,
//! which de-interleave once into reusable scratch planes and then run exactly
//! the same kernels.
//!
//! Load a packed model explicitly with [`Model::from_file`], then use
//! [`Model::detect`] on decoded pixels.
//!
//! # Score and confidence
//!
//! The models report different raw scores and derive confidence from them
//! differently, exactly as their references do:
//!
//! * OGSOV's score is the mean of five sigmoid probabilities in `[0, 1]`;
//! * OGSOX's score is the signed sum of five head scalars in `[-5, 5]`;
//! * OGSOX v2's score is the mean of five fold scores in `[-1, 1]`, with its
//!   threshold near `-0.8`.
//!
//! All report `confidence` as an unrounded percentage (`0..=100`), so a
//! caller that only wants an integer must truncate deliberately.

use std::cell::RefCell;

pub mod error;
pub mod lookup;
pub mod math;
mod models;
pub mod ogsov;
pub mod ogsox;
pub mod ogsox_v2;
pub mod rgb;
pub mod weights;

pub use error::{Error, Result};
pub use models::Model;
pub use ogsox_v2::OgsoxV2Model;
pub use rgb::{PlanarScratch, PlaneView, RgbView};
pub use weights::{OgsovModel, OgsoxModel};

/// A prediction from the loaded model.
#[derive(Debug)]
pub enum Prediction {
    Ogsov(ogsov::OgsovPrediction),
    Ogsox(ogsox::OgsoxPrediction),
    OgsoxV2(ogsox_v2::OgsoxV2Prediction),
}

impl Model {
    /// Classify a packed uint8 RGB or RGBA frame. Alpha is ignored.
    pub fn detect(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
        channels: usize,
    ) -> Result<Prediction> {
        match self {
            Self::Ogsov(model) => {
                detect_ogsov(model, pixels, width, height, channels).map(Prediction::Ogsov)
            }
            Self::Ogsox(model) => {
                detect_ogsox(model, pixels, width, height, channels).map(Prediction::Ogsox)
            }
            Self::OgsoxV2(model) => {
                ogsox_v2::detect(model, pixels, width, height, channels).map(Prediction::OgsoxV2)
            }
        }
    }
}

// --- interleaved input -----------------------------------------------------
//
// yosh decodes pages to interleaved RGB/RGBA. The scratch below is per thread
// and reused across pages: a decode pool worker that classifies page after page
// pays the allocation once, not once per page, and the two models never share
// state.

struct OgsovSession {
    scratch: ogsov::OgsovScratch,
    planes: PlanarScratch,
}

impl OgsovSession {
    fn new() -> Self {
        OgsovSession {
            scratch: ogsov::OgsovScratch::new(),
            planes: PlanarScratch::new(),
        }
    }
}

struct OgsoxSession {
    scratch: ogsox::OgsoxScratch,
    planes: PlanarScratch,
}

impl OgsoxSession {
    fn new() -> Self {
        OgsoxSession {
            scratch: ogsox::OgsoxScratch::new(),
            planes: PlanarScratch::new(),
        }
    }
}

thread_local! {
    static OGSOV_SESSION: RefCell<Option<OgsovSession>> = const { RefCell::new(None) };
    static OGSOX_SESSION: RefCell<Option<OgsoxSession>> = const { RefCell::new(None) };
}

/// The pixel count of an interleaved frame the strip paths can take: three or
/// four channels, and exactly the bytes its size needs.
fn interleaved_frame(pixels: &[u8], width: usize, height: usize, channels: usize) -> Option<usize> {
    width.checked_mul(height).filter(|&count| {
        count > 0
            && (channels == 3 || channels == 4)
            && count.checked_mul(channels) == Some(pixels.len())
    })
}

/// Run OGSOV on an interleaved RGB (`channels = 3`) or RGBA (`channels = 4`)
/// frame, using this thread's reusable workspace.
///
/// The alpha byte of an RGBA frame is ignored; a caller decides whether a
/// transparent frame is eligible for detection.
pub fn detect_ogsov(
    model: &OgsovModel,
    pixels: &[u8],
    width: usize,
    height: usize,
    channels: usize,
) -> Result<ogsov::OgsovPrediction> {
    OGSOV_SESSION.with(|session| {
        let mut session = session.borrow_mut();
        let session = session.get_or_insert_with(OgsovSession::new);
        let frame = interleaved_frame(pixels, width, height, channels)
            .filter(|&count| (ogsov::MIN_PIXELS..=u32::MAX as u64).contains(&(count as u64)));
        if frame.is_some() {
            let OgsovSession { scratch, planes } = session;
            let features = ogsov::extract_interleaved(
                pixels,
                width,
                height,
                channels,
                &model.lookup,
                scratch,
                planes,
            )?;
            return Ok(match features {
                Some(features) => ogsov::predict(model, &features, scratch, false),
                None => ogsov::OgsovPrediction::fast_gray(),
            });
        }
        // Anything the strips do not take, including every frame that is
        // rejected, goes the whole-frame way, which owns those answers.
        session.planes.adopt(pixels, width, height, channels)?;
        // A frame that is exactly gray cannot be a colour page, and the
        // de-interleave above already compared every channel: answer without
        // running the model, as the old detector did.
        if session.planes.is_gray() {
            return Ok(ogsov::OgsovPrediction::fast_gray());
        }
        let view = session.planes.view()?;
        let features =
            ogsov::extract_features(&view, &model.lookup, &mut session.scratch, false, false)?;
        Ok(ogsov::predict(
            model,
            &features,
            &mut session.scratch,
            false,
        ))
    })
}

/// Run OGSOX on an interleaved RGB (`channels = 3`) or RGBA (`channels = 4`)
/// frame, using this thread's reusable workspace.
pub fn detect_ogsox(
    model: &OgsoxModel,
    pixels: &[u8],
    width: usize,
    height: usize,
    channels: usize,
) -> Result<ogsox::OgsoxPrediction> {
    OGSOX_SESSION.with(|session| {
        let mut session = session.borrow_mut();
        let session = session.get_or_insert_with(OgsoxSession::new);
        if interleaved_frame(pixels, width, height, channels).is_some() {
            let OgsoxSession { scratch, planes } = session;
            if !ogsox::extract_interleaved(pixels, width, height, channels, model, scratch, planes)?
            {
                return Ok(ogsox::OgsoxPrediction::fast_gray());
            }
            let score = ogsox::score(model, scratch, false)?;
            return Ok(ogsox::OgsoxPrediction::from_score(score));
        }
        // As in `detect_ogsov`.
        session.planes.adopt(pixels, width, height, channels)?;
        if session.planes.is_gray() {
            return Ok(ogsox::OgsoxPrediction::fast_gray());
        }
        let view = session.planes.view()?;
        let score = ogsox::predict(model, &view, &mut session.scratch, false, false)?;
        Ok(ogsox::OgsoxPrediction::from_score(score))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_rgb_and_rgba_agree() {
        let (width, height) = (37, 23);
        let mut rgb = Vec::with_capacity(width * height * 3);
        let mut rgba = Vec::with_capacity(width * height * 4);
        for index in 0..width * height {
            let r = (index * 7) as u8;
            let g = (index * 11) as u8;
            let b = (index * 13) as u8;
            rgb.extend_from_slice(&[r, g, b]);
            rgba.extend_from_slice(&[r, g, b, 0]);
        }
        let mut planes = PlanarScratch::new();
        planes.adopt(&rgb, width, height, 3).expect("rgb");
        let rgb_red: Vec<u8> = planes.view().expect("view").red.row(0).to_vec();
        assert!(!planes.is_gray());
        planes.adopt(&rgba, width, height, 4).expect("rgba");
        let rgba = planes.view().expect("view");
        assert_eq!(rgba.red.row(0), rgb_red.as_slice());
        assert_eq!(rgba.pixel_count().expect("count"), (width * height) as u64);
    }

    #[test]
    fn a_short_interleaved_frame_is_rejected() {
        let mut planes = PlanarScratch::new();
        let error = planes.adopt(&[0u8; 11], 2, 2, 3).expect_err("must reject");
        assert!(matches!(error, Error::UnsupportedInput { .. }), "{error}");
        let error = planes.adopt(&[0u8; 12], 2, 2, 2).expect_err("must reject");
        assert!(matches!(error, Error::UnsupportedInput { .. }), "{error}");
    }
}
