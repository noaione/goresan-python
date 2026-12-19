use mangafilters::gray_shades;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::frame::HistogramInput;

#[pyclass(module = "goresan.gray_shades", frozen, get_all)]
struct GrayShade {
    shade: u16,
    count: u64,
    percentage: f64,
}

#[pyclass(module = "goresan.gray_shades", frozen)]
pub(crate) struct GrayShades {
    #[pyo3(get)]
    pub(crate) bit_depth: u8,
    shades: Vec<gray_shades::GrayShade>,
}

#[pymethods]
impl GrayShades {
    #[getter]
    fn shades(&self) -> Vec<GrayShade> {
        self.shades
            .iter()
            .map(|s| GrayShade {
                shade: s.shade,
                count: s.count,
                percentage: s.percentage,
            })
            .collect()
    }

    pub(crate) fn __len__(&self) -> usize {
        self.shades.len()
    }
}

/// Report significant gray shades and their percentages in the page.
#[pyfunction(signature = (image, *, bit_depth=None, threshold=0.01))]
fn analyze_gray_shades(
    image: &Bound<'_, PyAny>,
    bit_depth: Option<u8>,
    threshold: f64,
) -> PyResult<GrayShades> {
    if !(0.0..=100.0).contains(&threshold) {
        return Err(PyValueError::new_err("threshold must be between 0 and 100"));
    }
    let frame = HistogramInput::read(image, bit_depth)?;
    image.py().detach(|| {
        let (hist, bit_depth) = frame.count(false)?;
        Ok(GrayShades {
            bit_depth,
            shades: gray_shades::analyze_gray_shades(&hist, threshold),
        })
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<GrayShade>()?;
    module.add_class::<GrayShades>()?;
    module.add_function(wrap_pyfunction!(analyze_gray_shades, module)?)
}
