use mangafilters::histogram::Histogram;
use mangafilters::posterize::{self, PosterizeError};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

use crate::frame::{Frame, HistogramInput, max_sample};
use crate::gambaran;
#[cfg(feature = "vulkan")]
use crate::gpu::GpuFrame;
use crate::gray_shades::GrayShades;
use crate::lut::LookupTable;

fn to_py_err(error: PosterizeError) -> PyErr {
    if error == PosterizeError::Allocation {
        PyMemoryError::new_err(error.message())
    } else {
        PyValueError::new_err(error.message())
    }
}

fn resolve_bits(bits: Option<u8>, shades: Option<&GrayShades>, depth: u8) -> PyResult<u8> {
    let bits = match (bits, shades) {
        (Some(bits), None) => bits,
        (None, Some(shades)) if shades.bit_depth == depth => {
            let count = shades.__len__();
            if count == 0 {
                return Err(PyValueError::new_err(
                    "shade-derived posterization requires at least one shade",
                ));
            }
            (usize::BITS - (count - 1).leading_zeros()).max(1) as u8
        }
        (None, Some(_)) => {
            return Err(PyValueError::new_err(
                "gray shades bit depth does not match the image",
            ));
        }
        _ => return Err(PyValueError::new_err("pass either bits or gray shades")),
    };
    if !(1..=depth).contains(&bits) {
        return Err(PyValueError::new_err(format!(
            "posterize bits must be between 1 and {depth}"
        )));
    }
    Ok(bits)
}

fn evenly_spaced_table(bits: u8, depth: u8) -> PyResult<LookupTable> {
    if depth == 8 {
        posterize::posterize_lut(bits)
            .map(|table| LookupTable::U8(Box::new(table)))
            .ok_or_else(|| PyValueError::new_err("invalid posterize bits"))
    } else {
        posterize::posterize_lut_u16(bits, depth)
            .map(LookupTable::U16)
            .map_err(to_py_err)
    }
}

fn fitted_table(hist: &Histogram, bits: u8, depth: u8) -> PyResult<LookupTable> {
    let levels = posterize::lloyd_max_levels(hist.counts(), 1usize << bits).map_err(to_py_err)?;
    if depth == 8 {
        posterize::posterize_lut_from_levels_u8(&levels)
            .map(|table| LookupTable::U8(Box::new(table)))
            .map_err(to_py_err)
    } else {
        posterize::posterize_lut_from_levels_u16(&levels, max_sample(depth))
            .map(LookupTable::U16)
            .map_err(to_py_err)
    }
}

/// Reduce the number of levels in each plane, preserving the input sample format.
#[pyfunction(signature = (image, *, bits=None, method=0, shades=None, bit_depth=None))]
fn apply_posterize<'py>(
    image: &Bound<'py, PyAny>,
    bits: Option<u8>,
    method: u8,
    shades: Option<PyRef<'py, GrayShades>>,
    bit_depth: Option<u8>,
) -> PyResult<Bound<'py, PyAny>> {
    if method > 1 {
        return Err(PyValueError::new_err("posterize method must be 0 or 1"));
    }
    if let Some(page) = gambaran::float_image(image)? {
        gambaran::check_depth(&page, bit_depth)?;
        let page16 = gambaran::to_integer(&page)?;
        let result = apply_posterize(&page16, bits, method, shades, None)?;
        return gambaran::to_float(&result, &page);
    }
    if gambaran::is_palette(image)? {
        gambaran::check_depth(image, bit_depth)?;
        let bits = resolve_bits(bits, shades.as_deref(), 8)?;
        let table = if method == 1 {
            // Fitted to the colours as often as the page uses them.
            let (histogram, _) = HistogramInput::read(image, None)?.count(false)?;
            fitted_table(&histogram, bits, 8)?
        } else {
            evenly_spaced_table(bits, 8)?
        };
        return gambaran::map_palette(image, &table);
    }
    let py = image.py();
    #[cfg(feature = "vulkan")]
    if let Ok(frame) = image.cast::<GpuFrame>() {
        let frame = frame.get();
        frame.check_depth(bit_depth)?;
        let depth = frame.integer_depth()?;
        let bits = resolve_bits(bits, shades.as_deref(), depth)?;
        let result = py.detach(|| {
            let table = if method == 1 {
                fitted_table(&frame.histogram(false)?, bits, depth)?
            } else {
                evenly_spaced_table(bits, depth)?
            };
            frame.map(table)
        })?;
        return Bound::new(py, result).map(Bound::into_any);
    }

    let mut frame = Frame::read(image, bit_depth, false)?;
    let depth = frame.format.integer_depth()?;
    let bits = resolve_bits(bits, shades.as_deref(), depth)?;
    py.detach(|| -> PyResult<()> {
        let table = if method == 1 {
            fitted_table(&frame.histogram(false)?, bits, depth)?
        } else {
            evenly_spaced_table(bits, depth)?
        };
        table.apply(&mut frame);
        Ok(())
    })?;
    frame.into_python(py)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(apply_posterize, module)?)
}
