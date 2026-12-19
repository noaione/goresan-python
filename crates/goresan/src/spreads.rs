use std::collections::BTreeMap;

use mangaspreads as core;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyMapping};

use crate::pixels::Pixels;

fn to_py_err(e: core::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Wrap the shared buffer with dimensions and channels validated for the spread engine.
struct SpreadPage {
    width: u32,
    height: u32,
    channels: core::Channels,
    data: Vec<u8>,
}

impl SpreadPage {
    fn from_object(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let pixels = Pixels::read(obj, &[1, 3, 4])?;
        let channels = match pixels.channels {
            1 => core::Channels::Gray,
            3 => core::Channels::Rgb,
            _ => core::Channels::Rgba,
        };
        let width =
            u32::try_from(pixels.width).map_err(|_| PyValueError::new_err("image too wide"))?;
        let height =
            u32::try_from(pixels.height).map_err(|_| PyValueError::new_err("image too tall"))?;
        Ok(Self {
            width,
            height,
            channels,
            data: pixels.data,
        })
    }

    fn image(&self) -> core::PageImage<'_> {
        core::PageImage {
            width: self.width,
            height: self.height,
            channels: self.channels,
            data: &self.data,
        }
    }
}

/// Edge bands of one page, as computed by `edge_features`.
#[pyclass(module = "goresan.spreads", frozen, from_py_object)]
#[derive(Clone)]
struct EdgeFeatures(core::EdgeFeatures);

#[pymethods]
impl EdgeFeatures {
    // the panel-border flags default to off, so older five-field pickles still load
    #[new]
    #[pyo3(signature = (height, width, paper, left, right, left_has_panel_border=false, right_has_panel_border=false))]
    fn new(
        height: u32,
        width: u32,
        paper: f64,
        left: &[u8],
        right: &[u8],
        left_has_panel_border: bool,
        right_has_panel_border: bool,
    ) -> PyResult<Self> {
        let band = |raw: &[u8]| {
            let (chunks, tail) = raw.as_chunks::<4>();
            if !tail.is_empty() {
                return Err(PyValueError::new_err("band has the wrong size"));
            }
            let samples: Vec<f32> = chunks.iter().map(|b| f32::from_le_bytes(*b)).collect();
            core::Band::from_vec(samples)
                .ok_or_else(|| PyValueError::new_err("band has the wrong size"))
        };
        Ok(Self(core::EdgeFeatures {
            height,
            width,
            left: band(left)?,
            right: band(right)?,
            paper,
            left_has_panel_border,
            right_has_panel_border,
        }))
    }

    #[getter]
    fn height(&self) -> u32 {
        self.0.height
    }

    #[getter]
    fn width(&self) -> u32 {
        self.0.width
    }

    /// Brightness of blank paper on this page.
    #[getter]
    fn paper(&self) -> f64 {
        self.0.paper
    }

    #[getter]
    fn portrait(&self) -> bool {
        self.0.portrait()
    }

    /// A straight vertical panel frame runs along the inner left margin.
    #[getter]
    fn left_has_panel_border(&self) -> bool {
        self.0.left_has_panel_border
    }

    /// A straight vertical panel frame runs along the inner right margin.
    #[getter]
    fn right_has_panel_border(&self) -> bool {
        self.0.right_has_panel_border
    }

    /// Left band as little-endian float32, column-major (`EDGE_BAND` columns of `WORK_H` rows).
    #[getter]
    fn left<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        band_bytes(py, &self.0.left)
    }

    #[getter]
    fn right<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        band_bytes(py, &self.0.right)
    }

    fn __getnewargs__<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        u32,
        u32,
        f64,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        bool,
        bool,
    ) {
        (
            self.0.height,
            self.0.width,
            self.0.paper,
            band_bytes(py, &self.0.left),
            band_bytes(py, &self.0.right),
            self.0.left_has_panel_border,
            self.0.right_has_panel_border,
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "EdgeFeatures(width={}, height={}, paper={})",
            self.0.width, self.0.height, self.0.paper
        )
    }
}

fn band_bytes<'py>(py: Python<'py>, band: &core::Band) -> Bound<'py, PyBytes> {
    let raw: Vec<u8> = band
        .as_slice()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    PyBytes::new(py, &raw)
}

/// Result of scoring one seam.
#[pyclass(module = "goresan.spreads", frozen, get_all)]
#[derive(Clone)]
struct SeamScore {
    is_spread: bool,
    reason: String,
    /// Seam difference / in-page column difference (~1 = seamless).
    seam_ratio: f64,
    /// Median correlation of the detail along the seam.
    corr: f64,
    /// Share of the (emptier) edge that is artwork.
    coverage: f64,
    /// Pieces of the edge with detail on both sides.
    segments: usize,
    /// Seam fit / best fit with any other page; NaN when not computed.
    distinct: f64,
    /// Mean absolute difference across the seam.
    mad: f64,
    /// Columns trimmed from the left page's inner edge for the best fit.
    trim_left: usize,
    /// Columns trimmed from the right page's inner edge for the best fit.
    trim_right: usize,
}

impl From<core::SeamScore> for SeamScore {
    fn from(s: core::SeamScore) -> Self {
        Self {
            is_spread: s.is_spread,
            reason: s.reason.to_string(),
            seam_ratio: s.seam_ratio,
            corr: s.corr,
            coverage: s.coverage,
            segments: s.segments,
            distinct: s.distinct,
            mad: s.mad,
            trim_left: s.trim_left,
            trim_right: s.trim_right,
        }
    }
}

#[pymethods]
impl SeamScore {
    fn __repr__(&self) -> String {
        format!(
            "SeamScore(is_spread={}, reason={:?}, seam_ratio={:.3}, corr={:.3}, coverage={:.3}, segments={}, distinct={:.3})",
            if self.is_spread { "True" } else { "False" },
            self.reason,
            self.seam_ratio,
            self.corr,
            self.coverage,
            self.segments,
            self.distinct
        )
    }
}

/// One detected (or forced) spread.
#[pyclass(module = "goresan.spreads", frozen, get_all)]
#[derive(Clone)]
struct SpreadResult {
    /// Lower page number.
    first: u64,
    /// Higher page number.
    second: u64,
    /// Page number of the left half.
    left: u64,
    /// Page number of the right half.
    right: u64,
    /// Came from `pairs` rather than detection.
    forced: bool,
    /// `None` for forced pairs.
    score: Option<SeamScore>,
}

#[pymethods]
impl SpreadResult {
    fn __repr__(&self) -> String {
        format!(
            "SpreadResult(first={}, second={}, left={}, right={}, forced={})",
            self.first,
            self.second,
            self.left,
            self.right,
            if self.forced { "True" } else { "False" }
        )
    }
}

impl From<core::SpreadResult> for SpreadResult {
    fn from(r: core::SpreadResult) -> Self {
        Self {
            first: r.first,
            second: r.second,
            left: r.left,
            right: r.right,
            forced: r.forced,
            score: r.score.map(Into::into),
        }
    }
}

/// Thresholds for the absolute and distinctiveness checks.
#[pyclass(module = "goresan.spreads", frozen, get_all, from_py_object)]
#[derive(Clone)]
struct DetectionParams {
    max_distinct: f64,
    max_seam_ratio: f64,
    min_coverage: f64,
    min_segments: usize,
    height_tol: f64,
    /// The smoothed seam strip must vary at least this much.
    min_macro_std: f64,
    /// Minimum median correlation of the seam detail (hatched seams are exempt).
    min_corr: f64,
}

#[pymethods]
impl DetectionParams {
    #[new]
    #[pyo3(signature = (*, max_distinct=0.7, max_seam_ratio=2.5, min_coverage=0.05, min_segments=3, height_tol=0.02, min_macro_std=6.0, min_corr=0.25))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_distinct: f64,
        max_seam_ratio: f64,
        min_coverage: f64,
        min_segments: usize,
        height_tol: f64,
        min_macro_std: f64,
        min_corr: f64,
    ) -> Self {
        Self {
            max_distinct,
            max_seam_ratio,
            min_coverage,
            min_segments,
            height_tol,
            min_macro_std,
            min_corr,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "DetectionParams(max_distinct={}, max_seam_ratio={}, min_coverage={}, min_segments={}, height_tol={}, min_macro_std={}, min_corr={})",
            self.max_distinct,
            self.max_seam_ratio,
            self.min_coverage,
            self.min_segments,
            self.height_tol,
            self.min_macro_std,
            self.min_corr
        )
    }
}

fn core_params(p: Option<DetectionParams>) -> core::DetectionParams {
    p.map_or_else(core::DetectionParams::default, |p| core::DetectionParams {
        max_distinct: p.max_distinct,
        max_seam_ratio: p.max_seam_ratio,
        min_coverage: p.min_coverage,
        min_segments: p.min_segments,
        height_tol: p.height_tol,
        min_macro_std: p.min_macro_std,
        min_corr: p.min_corr,
    })
}

/// Compute the edge bands of one decoded page (uint8 array of shape (H, W) or (H, W, 1|3|4)).
#[pyfunction]
fn edge_features(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<EdgeFeatures> {
    let px = SpreadPage::from_object(image)?;
    Ok(EdgeFeatures(py.detach(|| core::edge_features(&px.image()))))
}

/// Edge bands of many pages in parallel, keyed by page number.
#[pyfunction]
#[pyo3(signature = (pages, *, threads=None))]
fn compute_features(
    py: Python<'_>,
    pages: &Bound<'_, PyMapping>,
    threads: Option<usize>,
) -> PyResult<BTreeMap<u64, EdgeFeatures>> {
    let owned = read_pages(pages)?;
    let out = py.detach(|| {
        let inputs: Vec<core::PageInput> = owned
            .iter()
            .map(|(n, p)| core::PageInput {
                number: *n,
                image: p.image(),
            })
            .collect();
        core::compute_features(&inputs, threads)
    });
    Ok(out
        .into_iter()
        .filter_map(|f| f.features.map(|x| (f.number, EdgeFeatures(x))))
        .collect())
}

fn read_pages(pages: &Bound<'_, PyMapping>) -> PyResult<Vec<(u64, SpreadPage)>> {
    pages
        .items()?
        .iter()
        .map(|entry| {
            let (number, image): (u64, Bound<'_, PyAny>) = entry.extract()?;
            Ok((number, SpreadPage::from_object(&image)?))
        })
        .collect()
}

/// Score the seam between two decoded pages on their own (the strict rule, no other pages to compare to).
#[pyfunction]
#[pyo3(signature = (left, right, *, params=None))]
fn score_seam(
    py: Python<'_>,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    params: Option<DetectionParams>,
) -> PyResult<SeamScore> {
    let (l, r) = (
        SpreadPage::from_object(left)?,
        SpreadPage::from_object(right)?,
    );
    let p = core_params(params);
    Ok(py
        .detach(|| core::score_seam(&l.image(), &r.image(), &p))
        .into())
}

/// Find spreads among decoded pages (`{page_number: uint8 array}`); nothing is joined or written.
#[pyfunction]
#[pyo3(signature = (pages, *, rtl=false, pairs=Vec::new(), detect=true, threads=None, params=None))]
fn detect_spreads(
    py: Python<'_>,
    pages: &Bound<'_, PyMapping>,
    rtl: bool,
    pairs: Vec<(u64, u64)>,
    detect: bool,
    threads: Option<usize>,
    params: Option<DetectionParams>,
) -> PyResult<Vec<SpreadResult>> {
    let owned = read_pages(pages)?;
    let opts = core::DetectOptions {
        rtl,
        pairs,
        detect,
        threads,
        params: core_params(params),
    };
    py.detach(|| {
        let inputs: Vec<core::PageInput> = owned
            .iter()
            .map(|(n, p)| core::PageInput {
                number: *n,
                image: p.image(),
            })
            .collect();
        core::detect_spreads(&inputs, &opts)
    })
    .map(|r| r.into_iter().map(Into::into).collect())
    .map_err(to_py_err)
}

/// Like `detect_spreads`, from precomputed `{page_number: EdgeFeatures | None}` (`None` = unreadable page).
#[pyfunction]
#[pyo3(signature = (features, *, rtl=false, pairs=Vec::new(), detect=true, params=None))]
fn detect_from_features(
    py: Python<'_>,
    features: &Bound<'_, PyMapping>,
    rtl: bool,
    pairs: Vec<(u64, u64)>,
    detect: bool,
    params: Option<DetectionParams>,
) -> PyResult<Vec<SpreadResult>> {
    let opts = core::DetectOptions {
        rtl,
        pairs,
        detect,
        threads: None,
        params: core_params(params),
    };
    let entries: Vec<core::PageFeatures> = features
        .items()?
        .iter()
        .map(|entry| {
            let (number, features): (u64, Option<EdgeFeatures>) = entry.extract()?;
            Ok(core::PageFeatures {
                number,
                features: features.map(|f| f.0),
            })
        })
        .collect::<PyResult<_>>()?;
    py.detach(|| core::detect_from_features(&entries, &opts))
        .map(|r| r.into_iter().map(Into::into).collect())
        .map_err(to_py_err)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<DetectionParams>()?;
    module.add_class::<EdgeFeatures>()?;
    module.add_class::<SeamScore>()?;
    module.add_class::<SpreadResult>()?;
    module.add_function(wrap_pyfunction!(compute_features, module)?)?;
    module.add_function(wrap_pyfunction!(detect_from_features, module)?)?;
    module.add_function(wrap_pyfunction!(detect_spreads, module)?)?;
    module.add_function(wrap_pyfunction!(edge_features, module)?)?;
    module.add_function(wrap_pyfunction!(score_seam, module)?)?;
    module.add("EDGE_BAND", core::EDGE_BAND)?;
    module.add("WORK_H", core::WORK_H)
}
