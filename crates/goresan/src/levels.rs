use mangafilters::levels::{self, LevelError};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

use crate::frame::{Frame, Samples, max_sample};
use crate::gambaran;
#[cfg(feature = "vulkan")]
use crate::gpu::GpuFrame;
use crate::lut::LookupTable;
use crate::peaks::PeakStats;

fn to_py_err(error: LevelError) -> PyErr {
    if error == LevelError::Allocation {
        PyMemoryError::new_err(error.message())
    } else {
        PyValueError::new_err(error.message())
    }
}

fn code_value(value: f64, name: &str, max: u16) -> PyResult<i64> {
    if !(0.0..=f64::from(max)).contains(&value) || value.fract() != 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a whole code value between 0 and {max}"
        )));
    }
    Ok(value as i64)
}

struct Adjustment {
    black: Option<f64>,
    white: Option<f64>,
    gamma: f64,
    peak_offset: i64,
    auto_gamma: bool,
    stats: Option<PeakStats>,
}

impl Adjustment {
    fn table(&self, depth: u8) -> PyResult<LookupTable> {
        let max = max_sample(depth);
        let (raw_black, white) = match self.stats {
            Some(stats) if stats.bit_depth == depth => {
                (i64::from(stats.black), i64::from(stats.white()))
            }
            Some(_) => {
                return Err(PyValueError::new_err(
                    "peak stats bit depth does not match the image",
                ));
            }
            None => (
                code_value(self.black.unwrap_or(0.0), "black", max)?,
                code_value(self.white.unwrap_or(f64::from(max)), "white", max)?,
            ),
        };
        let black = raw_black.checked_add(self.peak_offset).ok_or_else(|| {
            PyValueError::new_err("black plus peak_offset exceeds the integer range")
        })?;
        if !(0..=i64::from(max)).contains(&black) || black >= white {
            return Err(PyValueError::new_err(format!(
                "black plus peak_offset must be within the sample range and below white ({white}), got {black}"
            )));
        }
        let gamma = if self.auto_gamma {
            levels::automatic_gamma_for_range(raw_black as u16, max).ok_or_else(|| {
                PyValueError::new_err(
                    "auto_gamma requires a raw black point below half the sample range",
                )
            })?
        } else {
            self.gamma
        };
        if depth == 8 {
            levels::levels_lut(levels::percent_black(black), white as f64, gamma)
                .map(|table| LookupTable::U8(Box::new(table)))
                .map_err(to_py_err)
        } else {
            levels::levels_lut_u16(black as u16, white as u16, gamma, max)
                .map(LookupTable::U16)
                .map_err(to_py_err)
        }
    }

    fn apply_float(&self, frame: &mut Frame) -> PyResult<()> {
        if frame.is_yuv() || self.stats.is_some() || self.peak_offset != 0 || self.auto_gamma {
            return Err(PyValueError::new_err(
                "float32 levels require Gray or RGB with fixed endpoints, and no peak offset or auto_gamma",
            ));
        }
        let black = self.black.unwrap_or(0.0) / 255.0;
        let white = self.white.unwrap_or(255.0) / 255.0;
        levels::validate(black, white, self.gamma).map_err(to_py_err)?;
        for plane in frame.planes_mut() {
            if let Samples::F32(samples) = &mut plane.samples {
                for sample in samples {
                    *sample = levels::apply_float_level(*sample, black, white, self.gamma);
                }
            }
        }
        Ok(())
    }
}

#[pyfunction]
fn apply_levels<'py>(
    image: &Bound<'py, PyAny>,
    bit_depth: Option<u8>,
    endpoints: (Option<f64>, Option<f64>),
    gamma: f64,
    peak_offset: i64,
    auto_gamma: bool,
    stats: Option<PyRef<'py, PeakStats>>,
) -> PyResult<Bound<'py, PyAny>> {
    // Peaks of a float image are measured at 16 bits, so apply them there.
    if stats.is_some()
        && let Some(page) = gambaran::float_image(image)?
    {
        gambaran::check_depth(&page, bit_depth)?;
        let result = apply_levels(
            &gambaran::to_integer(&page)?,
            None,
            endpoints,
            gamma,
            peak_offset,
            auto_gamma,
            stats,
        )?;
        return gambaran::to_float(&result, &page);
    }
    let stats = stats.map(|stats| *stats);
    let (black, white) = endpoints;
    if stats.is_some() && (black.is_some() || white.is_some()) {
        return Err(PyValueError::new_err(
            "pass either stats or fixed black and white endpoints",
        ));
    }
    let adjustment = Adjustment {
        black,
        white,
        gamma,
        peak_offset,
        auto_gamma,
        stats,
    };
    if gambaran::is_palette(image)? {
        gambaran::check_depth(image, bit_depth)?;
        return gambaran::map_palette(image, &adjustment.table(8)?);
    }
    let py = image.py();
    #[cfg(feature = "vulkan")]
    if let Ok(frame) = image.cast::<GpuFrame>() {
        let frame = frame.get();
        frame.check_depth(bit_depth)?;
        let depth = frame.integer_depth()?;
        let result = py.detach(|| frame.map(adjustment.table(depth)?))?;
        return Bound::new(py, result).map(Bound::into_any);
    }

    let mut frame = Frame::read(image, bit_depth, true)?;
    py.detach(|| {
        if let Some(depth) = frame.format.depth() {
            adjustment.table(depth)?.apply(&mut frame);
            Ok(())
        } else {
            adjustment.apply_float(&mut frame)
        }
    })?;
    frame.into_python(py)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(apply_levels, module)?)
}
