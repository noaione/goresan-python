use mangafilters::deblur::LUMA_WEIGHTS;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use unsize::{Algorithm, Magnitude, SignCounts};

use crate::frame::{Frame, Samples, max_sample};

#[pyclass(module = "goresan.unsize", frozen, get_all)]
#[derive(Clone, Copy)]
struct Resolution {
    size: usize,
    confidence: f32,
}

#[pyclass(module = "goresan.unsize", frozen)]
struct Detection {
    widths: Vec<Resolution>,
    heights: Vec<Resolution>,
}

#[pymethods]
impl Detection {
    #[getter]
    fn widths(&self) -> Vec<Resolution> {
        self.widths.clone()
    }

    #[getter]
    fn heights(&self) -> Vec<Resolution> {
        self.heights.clone()
    }
}

fn from_native(resolutions: Vec<unsize::Resolution>) -> Vec<Resolution> {
    resolutions
        .into_iter()
        .map(|found| Resolution {
            size: found.size,
            confidence: found.confidence,
        })
        .collect()
}

/// Gray samples in 0..=1 for integers. Colour pages are reduced to luma with
/// the weights deblur uses; the detector only compares signs, so scale is free.
fn gray<T: Copy + Into<f32>>(samples: &[T], channels: usize, scale: f32) -> Vec<f32> {
    if channels == 1 {
        samples
            .iter()
            .map(|&sample| sample.into() * scale)
            .collect()
    } else {
        samples
            .chunks_exact(channels)
            .map(|pixel| {
                let [r, g, b] = [pixel[0], pixel[1], pixel[2]].map(Into::into);
                (r * LUMA_WEIGHTS[0] + g * LUMA_WEIGHTS[1] + b * LUMA_WEIGHTS[2]) * scale
            })
            .collect()
    }
}

/// every algorithm the binding exposes, for the error message.
const ALGORITHMS: &[&str] = &[SignCounts::NAME, Magnitude::NAME];

fn detect_with<T: Algorithm + Copy + Sync>(
    method: T,
    image: &Bound<'_, PyAny>,
    bit_depth: Option<u8>,
    range: usize,
    threshold: Option<f32>,
    threads: usize,
) -> PyResult<Detection> {
    let mut options = unsize::Options::for_method(method);
    options.range = range;
    options.threads = threads;
    if let Some(threshold) = threshold {
        options.threshold = threshold;
    }
    options
        .validate()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let frame = Frame::read(image, bit_depth, true)?;
    image.py().detach(|| {
        let plane = frame.luma_source();
        let (width, height) = (plane.shape.width, plane.shape.height);
        let channels = plane.shape.channels();
        let scale = frame
            .format
            .depth()
            .map_or(1.0, |depth| 1.0 / f32::from(max_sample(depth)));
        let pixels = match &plane.samples {
            Samples::U8(samples) => gray(samples, channels, scale),
            Samples::U16(samples) => gray(samples, channels, scale),
            Samples::F32(samples) => gray(samples, channels, scale),
        };
        let found = unsize::detect(&pixels, width, height, &options)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Detection {
            widths: from_native(found.widths),
            heights: from_native(found.heights),
        })
    })
}

/// Find the source size an upscaled page was resized from.
#[pyfunction(signature = (image, *, bit_depth=None, method="sign", range=12, threshold=None, threads=0))]
fn detect_resolution(
    image: &Bound<'_, PyAny>,
    bit_depth: Option<u8>,
    method: &str,
    range: usize,
    threshold: Option<f32>,
    threads: usize,
) -> PyResult<Detection> {
    match method {
        SignCounts::NAME => detect_with(SignCounts, image, bit_depth, range, threshold, threads),
        Magnitude::NAME => detect_with(Magnitude, image, bit_depth, range, threshold, threads),
        _ => Err(PyValueError::new_err(format!(
            "unknown method {method:?}, expected one of: {}",
            ALGORITHMS.join(", ")
        ))),
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Resolution>()?;
    module.add_class::<Detection>()?;
    module.add_function(wrap_pyfunction!(detect_resolution, module)?)
}
