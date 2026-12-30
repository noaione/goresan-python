use std::path::PathBuf;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

#[cfg(feature = "vulkan")]
use crate::gpu::GpuFrame;
use crate::pixels::Pixels;

pub(crate) fn to_py_err(error: mangacolor::Error) -> PyErr {
    let message = error.to_string();
    match error {
        mangacolor::Error::Asset { .. } => PyRuntimeError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

#[pyclass(module = "goresan.color", frozen)]
struct OgsovPrediction {
    #[pyo3(get)]
    score: f32,
    #[pyo3(get)]
    is_color: bool,
    #[pyo3(get)]
    confidence: f64,
    #[pyo3(get)]
    fast_gray: bool,
    probabilities: [f32; mangacolor::weights::OGSOV_CLASSIFIERS],
}

#[pymethods]
impl OgsovPrediction {
    #[getter]
    fn probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.probabilities)
    }
}

#[pyclass(module = "goresan.color", frozen, get_all)]
struct OgsoxPrediction {
    score: f32,
    is_color: bool,
    confidence: f64,
    fast_gray: bool,
}

#[pyclass(module = "goresan.color", frozen)]
struct OgsoxV2Prediction(mangacolor::ogsox_v2::OgsoxV2Prediction);

#[pymethods]
impl OgsoxV2Prediction {
    #[getter]
    fn score(&self) -> f32 {
        self.0.score
    }

    #[getter]
    fn is_color(&self) -> bool {
        self.0.is_color
    }

    #[getter]
    fn confidence(&self) -> f64 {
        self.0.confidence
    }

    #[getter]
    fn fast_gray(&self) -> bool {
        self.0.fast_gray
    }

    #[getter]
    fn tinted_gray(&self) -> bool {
        self.0.tinted_gray
    }

    #[getter]
    fn fold_scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.fold_scores)
    }
}

/// A loaded color classifier.
#[pyclass(module = "goresan.color", frozen)]
struct Model(mangacolor::Model);

#[pymethods]
impl Model {
    #[getter]
    fn family(&self) -> &'static str {
        self.0.family()
    }

    #[getter]
    fn revision(&self) -> u32 {
        self.0.revision()
    }

    /// Classify a uint8 RGB or RGBA buffer shaped (H, W, 3|4) or a Vulkan frame.
    fn detect<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        #[cfg(feature = "vulkan")]
        if let Ok(frame) = image.cast::<GpuFrame>() {
            let frame = frame.get();
            return prediction_to_py(py, py.detach(|| frame.classify(&self.0))?);
        }
        let px = Pixels::read(image, &[3, 4])?;
        let prediction = py
            .detach(|| self.0.detect(&px.data, px.width, px.height, px.channels))
            .map_err(to_py_err)?;
        prediction_to_py(py, prediction)
    }
}

fn prediction_to_py(
    py: Python<'_>,
    prediction: mangacolor::Prediction,
) -> PyResult<Bound<'_, PyAny>> {
    match prediction {
        mangacolor::Prediction::Ogsov(prediction) => {
            Bound::new(py, OgsovPrediction::from(prediction)).map(Bound::into_any)
        }
        mangacolor::Prediction::Ogsox(prediction) => {
            Bound::new(py, OgsoxPrediction::from(prediction)).map(Bound::into_any)
        }
        mangacolor::Prediction::OgsoxV2(prediction) => {
            Bound::new(py, OgsoxV2Prediction(prediction)).map(Bound::into_any)
        }
    }
}

/// Load one packed model. Its family and revision are identified by its header.
#[pyfunction]
fn load_model(py: Python<'_>, path: PathBuf) -> PyResult<Model> {
    py.detach(|| mangacolor::Model::from_file(path))
        .map(Model)
        .map_err(to_py_err)
}

impl From<mangacolor::ogsov::OgsovPrediction> for OgsovPrediction {
    fn from(p: mangacolor::ogsov::OgsovPrediction) -> Self {
        Self {
            score: p.score,
            is_color: p.is_color,
            confidence: p.confidence,
            fast_gray: p.fast_gray,
            probabilities: p.probabilities,
        }
    }
}

impl From<mangacolor::ogsox::OgsoxPrediction> for OgsoxPrediction {
    fn from(p: mangacolor::ogsox::OgsoxPrediction) -> Self {
        Self {
            score: p.score,
            is_color: p.is_color,
            confidence: p.confidence,
            fast_gray: p.fast_gray,
        }
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<OgsovPrediction>()?;
    module.add_class::<OgsoxPrediction>()?;
    module.add_class::<OgsoxV2Prediction>()?;
    module.add_class::<Model>()?;
    module.add_function(wrap_pyfunction!(load_model, module)?)
}
