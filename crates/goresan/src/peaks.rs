use mangafilters::book_peak::{BookOptions, BookPage, consensus};
use mangafilters::peaks::{self, PeakResult};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::frame::{HistogramInput, max_sample};

#[pyclass(module = "goresan.peaks", frozen)]
#[derive(Clone, Copy)]
struct PeakOptions {
    options: peaks::PeakOptions,
    #[pyo3(get)]
    median_filter: bool,
}

impl Default for PeakOptions {
    fn default() -> Self {
        Self {
            options: peaks::PeakOptions::default(),
            median_filter: true,
        }
    }
}

#[pymethods]
impl PeakOptions {
    #[new]
    #[pyo3(signature = (*, upper_limit=64, median_filter=true, peak_percentage=Some(0.25), peak_prominence=None, skip_white=false))]
    fn new(
        upper_limit: u8,
        median_filter: bool,
        peak_percentage: Option<f64>,
        peak_prominence: Option<f64>,
        skip_white: bool,
    ) -> PyResult<Self> {
        if upper_limit == 0 {
            return Err(PyValueError::new_err(
                "upper_limit must be between 1 and 255",
            ));
        }
        for (name, value) in [
            ("peak_percentage", peak_percentage),
            ("peak_prominence", peak_prominence),
        ] {
            if value.is_some_and(|value| !(0.0..=100.0).contains(&value)) {
                return Err(PyValueError::new_err(format!(
                    "{name} must be between 0 and 100"
                )));
            }
        }
        Ok(Self {
            options: peaks::PeakOptions {
                upper_limit,
                peak_percentage,
                peak_prominence,
                skip_white,
            },
            median_filter,
        })
    }

    #[getter]
    fn upper_limit(&self) -> u8 {
        self.options.upper_limit
    }

    #[getter]
    fn peak_percentage(&self) -> Option<f64> {
        self.options.peak_percentage
    }

    #[getter]
    fn peak_prominence(&self) -> Option<f64> {
        self.options.peak_prominence
    }

    #[getter]
    fn skip_white(&self) -> bool {
        self.options.skip_white
    }
}

#[pyclass(module = "goresan.peaks", frozen)]
#[derive(Clone, Copy)]
pub(crate) struct PeakStats {
    local: PeakResult,
    #[pyo3(get)]
    pub(crate) black: u16,
    #[pyo3(get)]
    darkest_gray: u16,
    #[pyo3(get)]
    pub(crate) bit_depth: u8,
    #[pyo3(get)]
    book_peak_used: bool,
    #[pyo3(get)]
    level_eligible: Option<bool>,
}

#[pymethods]
impl PeakStats {
    #[getter]
    pub(crate) fn white(&self) -> u16 {
        self.local.white
    }

    #[getter]
    fn black_found(&self) -> bool {
        self.local.black_found
    }

    #[getter]
    fn white_found(&self) -> bool {
        self.local.white_found
    }
}

/// Find the black and white peaks of one page in native sample units.
#[pyfunction(signature = (image, *, bit_depth=None, options=None))]
fn analyze_peaks(
    image: &Bound<'_, PyAny>,
    bit_depth: Option<u8>,
    options: Option<PyRef<'_, PeakOptions>>,
) -> PyResult<PeakStats> {
    let options = options.map_or_else(PeakOptions::default, |options| *options);
    let frame = HistogramInput::read(image, bit_depth)?;
    image.py().detach(|| {
        let (hist, bit_depth) = frame.count(options.median_filter)?;
        let local = peaks::find_local_peak(&hist, &options.options);
        let darkest_gray = hist
            .counts()
            .iter()
            .position(|&count| count != 0)
            .unwrap_or(usize::from(hist.max_value())) as u16;
        Ok(PeakStats {
            local,
            black: local.black,
            darkest_gray,
            bit_depth,
            book_peak_used: false,
            level_eligible: None,
        })
    })
}

/// Return corrected copies of the supplied per-page stats using the book majority.
#[pyfunction(signature = (
    stats, *, levelling_lower_limit=8,
    levelling_upper_limit=55, book_peak_tolerance=6, peak_offset=0
))]
fn resolve_book_peaks(
    stats: &Bound<'_, PyAny>,
    levelling_lower_limit: u8,
    levelling_upper_limit: u8,
    book_peak_tolerance: u8,
    peak_offset: i64,
) -> PyResult<Vec<PeakStats>> {
    if levelling_lower_limit >= levelling_upper_limit {
        return Err(PyValueError::new_err(
            "levelling_lower_limit must be below levelling_upper_limit",
        ));
    }
    if book_peak_tolerance > 127 {
        return Err(PyValueError::new_err(
            "book_peak_tolerance must be between 0 and 127",
        ));
    }
    let input = stats
        .try_iter()?
        .map(|item| Ok(*item?.extract::<PyRef<'_, PeakStats>>()?))
        .collect::<PyResult<Vec<_>>>()?;
    let Some(first) = input.first() else {
        return Err(PyValueError::new_err(
            "book correction requires stats for at least one page",
        ));
    };
    let depth = first.bit_depth;
    if input.iter().any(|page| page.bit_depth != depth) {
        return Err(PyValueError::new_err(
            "book stats must all have the same bit depth",
        ));
    }
    let max = i64::from(max_sample(depth));
    let policy = BookOptions {
        lower: i64::from(levelling_lower_limit) * max / 255,
        upper: (i64::from(levelling_upper_limit) * max + 254) / 255,
        offset: peak_offset,
        tolerance: i64::from(book_peak_tolerance) * max / 255,
    };
    Ok(stats.py().detach(|| {
        let pages: Vec<_> = input
            .iter()
            .map(|page| BookPage {
                peaks: page.local,
                has_dark: i64::from(page.darkest_gray) * 255
                    <= i64::from(levelling_upper_limit) * max,
            })
            .collect();
        let shared = consensus(&pages, policy);
        input
            .into_iter()
            .zip(pages)
            .map(|(stats, page)| {
                let result = policy.resolve(page, shared);
                PeakStats {
                    black: result.peaks.black,
                    book_peak_used: result.used_book_peak,
                    level_eligible: Some(result.eligible),
                    ..stats
                }
            })
            .collect()
    }))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PeakOptions>()?;
    module.add_class::<PeakStats>()?;
    module.add_function(wrap_pyfunction!(analyze_peaks, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_book_peaks, module)?)
}
