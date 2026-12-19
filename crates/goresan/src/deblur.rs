use mangafilters::deblur::{
    DeblurError, LUMA_WEIGHTS, Method, Params, Quantisation, SampleFormat, Workspace,
};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

use crate::frame::{Frame, Samples};
#[cfg(feature = "vulkan")]
use crate::gpu::GpuFrame;
use crate::pixels::Shape;

fn to_py_err(error: DeblurError) -> PyErr {
    if error == DeblurError::Allocation {
        PyMemoryError::new_err(error.message())
    } else {
        PyValueError::new_err(error.message())
    }
}

#[pyfunction]
fn apply_deblur<'py>(
    image: &Bound<'py, PyAny>,
    bit_depth: Option<u8>,
    method: u8,
    radius: f32,
    strength: Option<f32>,
    iterations: i64,
    mask: (f32, f32),
) -> PyResult<Bound<'py, PyAny>> {
    let method = match method {
        0 => Method::Deconvolution,
        1 => Method::EdgeSharpen,
        _ => return Err(PyValueError::new_err("deblur method must be 0 or 1")),
    };
    let params = Params {
        method,
        radius,
        strength: strength.unwrap_or_else(|| method.default_strength()),
        iterations: if method == Method::Deconvolution {
            u32::try_from(iterations).map_err(|_| to_py_err(DeblurError::Iterations))?
        } else {
            0
        },
        threshold: mask.0,
        overshoot: mask.1,
    };
    params.validate().map_err(to_py_err)?;
    let py = image.py();
    #[cfg(feature = "vulkan")]
    if let Ok(frame) = image.cast::<GpuFrame>() {
        let frame = frame.get();
        frame.check_depth(bit_depth)?;
        let result = py.detach(|| frame.deblur(&params))?;
        return Bound::new(py, result).map(Bound::into_any);
    }
    let mut frame = Frame::read(image, bit_depth, true)?;
    let format = frame.format.depth().map_or(SampleFormat::Float32, |depth| {
        SampleFormat::Integer(u32::from(depth))
    });
    let quant = Quantisation::new(format)
        .ok_or_else(|| PyValueError::new_err("unsupported deblur sample format"))?;
    py.detach(|| -> PyResult<()> {
        let plane = &mut frame.planes_mut()[0];
        let rounded = |code| {
            (f64::from(code) * quant.inverse)
                .round_ties_even()
                .clamp(0.0, quant.max_value)
        };
        match &mut plane.samples {
            Samples::U8(samples) => restore(samples, plane.shape, &params, quant, |code| {
                rounded(code) as u8
            }),
            Samples::U16(samples) => restore(samples, plane.shape, &params, quant, |code| {
                rounded(code) as u16
            }),
            Samples::F32(samples) => restore(samples, plane.shape, &params, quant, |code| {
                (f64::from(code) * quant.inverse) as f32
            }),
        }
    })?;
    frame.into_python(py)
}

fn restore<T: Copy + Into<f32>>(
    samples: &mut [T],
    shape: Shape,
    params: &Params,
    quant: Quantisation,
    write: impl Fn(f32) -> T,
) -> PyResult<()> {
    let Shape { width, height, .. } = shape;
    let mut workspace = Workspace::new();
    workspace.prepare(width, height).map_err(to_py_err)?;
    let maximum = if quant.float {
        1.0
    } else {
        quant.max_value as f32
    };
    let code = |sample: T| sample.into() * quant.scale;
    if shape.channels() == 3 {
        if samples
            .iter()
            .any(|&sample| !(0.0..=maximum).contains(&sample.into()))
        {
            return Err(PyValueError::new_err(
                "RGB samples must be within the deblur sample range",
            ));
        }
        for (pixel, luma) in samples.as_chunks::<3>().0.iter().zip(workspace.luma_mut()) {
            let [r, g, b] = pixel.map(code);
            *luma = r * LUMA_WEIGHTS[0] + g * LUMA_WEIGHTS[1] + b * LUMA_WEIGHTS[2];
        }
    } else {
        for (&sample, luma) in samples.iter().zip(workspace.luma_mut()) {
            *luma = code(sample);
        }
    }
    workspace
        .restore(width, height, params)
        .map_err(to_py_err)?;
    if shape.channels() == 3 {
        for ((pixel, &restored), &luma) in samples
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(workspace.restored())
            .zip(workspace.luma())
        {
            let [r, g, b] = pixel.map(code);
            let low = r.min(g).min(b);
            let high = r.max(g).max(b);
            let offset = (restored - luma).max(-low).min(255.0 - high);
            *pixel = [r, g, b].map(|value| write(value + offset));
        }
    } else {
        for (sample, &restored) in samples.iter_mut().zip(workspace.restored()) {
            *sample = write(restored);
        }
    }
    Ok(())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(apply_deblur, module)?)
}
