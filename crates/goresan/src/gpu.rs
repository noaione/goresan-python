use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

#[cfg(feature = "vulkan")]
use {
    crate::frame::{Frame, Samples, f32_bytes, shaped_view, u16_bytes},
    crate::lut::LookupTable,
    crate::pixels::Shape,
    pyo3::exceptions::{PyTypeError, PyValueError},
    pyo3::types::PyBytes,
    std::sync::Arc,
};

#[pyclass(module = "goresan.gpu", frozen)]
struct Device {
    #[cfg(feature = "vulkan")]
    inner: goresan_vulkan::Device,
}

#[pymethods]
impl Device {
    #[new]
    #[pyo3(signature = (device_index=0))]
    fn new(py: Python<'_>, device_index: usize) -> PyResult<Self> {
        #[cfg(feature = "vulkan")]
        {
            let inner = py
                .detach(|| goresan_vulkan::Device::new(device_index))
                .map_err(to_py_err)?;
            Ok(Self { inner })
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (py, device_index);
            Err(PyRuntimeError::new_err(
                "goresan was built without the vulkan feature",
            ))
        }
    }

    #[cfg(feature = "vulkan")]
    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    /// Upload a decoded image and retain its format on the device.
    #[cfg(feature = "vulkan")]
    #[pyo3(signature = (image, *, bit_depth=None))]
    fn upload(&self, image: &Bound<'_, PyAny>, bit_depth: Option<u8>) -> PyResult<GpuFrame> {
        let frame = Frame::read_with_channels(image, bit_depth, true, &[1, 3, 4])?;
        let bit_depth = frame.format.depth().unwrap_or(32);
        if frame.luma_source().shape.channels() == 4 && bit_depth != 8 {
            return Err(PyTypeError::new_err(
                "Vulkan RGBA upload requires uint8 samples",
            ));
        }
        let source = frame
            .source
            .as_ref()
            .map(|source| Arc::new(source.clone_ref(image.py())));
        image.py().detach(|| {
            let planes = frame
                .planes()
                .iter()
                .map(|plane| {
                    let shape = plane.shape;
                    let width = shape.width * shape.channels();
                    // Vulkan's packed-word shader expects little-endian samples.
                    let storage = match &plane.samples {
                        Samples::U8(samples) => self.inner.upload(samples, width, shape.height, 1),
                        Samples::U16(samples) if cfg!(target_endian = "little") => self
                            .inner
                            .upload(u16_bytes(samples), width, shape.height, 2),
                        Samples::U16(samples) => {
                            let bytes: Vec<u8> = samples
                                .iter()
                                .flat_map(|sample| sample.to_le_bytes())
                                .collect();
                            self.inner.upload(&bytes, width, shape.height, 2)
                        }
                        Samples::F32(samples) if cfg!(target_endian = "little") => self
                            .inner
                            .upload(f32_bytes(samples), width, shape.height, 4),
                        Samples::F32(samples) => {
                            let bytes: Vec<u8> = samples
                                .iter()
                                .flat_map(|sample| sample.to_le_bytes())
                                .collect();
                            self.inner.upload(&bytes, width, shape.height, 4)
                        }
                    }
                    .map_err(to_py_err)?;
                    Ok(GpuPlane {
                        shape,
                        storage: Arc::new(storage),
                    })
                })
                .collect::<PyResult<_>>()?;
            Ok(GpuFrame {
                device: self.inner.clone(),
                bit_depth,
                planes,
                source,
            })
        })
    }

    /// Download a device frame as the same buffer layout used by CPU filters.
    #[cfg(feature = "vulkan")]
    fn download<'py>(
        &self,
        py: Python<'py>,
        frame: &Bound<'_, GpuFrame>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let frame = frame.get();
        let (code, bytes) = match frame.bit_depth {
            8 => ("B", 1),
            32 => ("f", 4),
            _ => ("H", 2),
        };
        let download = |plane: &GpuPlane| {
            let owner = PyBytes::new_with(py, plane.storage.byte_len(), |output| {
                py.detach(|| {
                    self.inner
                        .download_into(&plane.storage, output)
                        .map_err(to_py_err)?;
                    if bytes != 1 && cfg!(target_endian = "big") {
                        output.chunks_exact_mut(bytes).for_each(<[u8]>::reverse);
                    }
                    Ok(())
                })
            })?;
            shaped_view(&owner, plane.shape, code)
        };
        let planes = frame
            .planes
            .iter()
            .map(download)
            .collect::<PyResult<Vec<_>>>()?;
        crate::gambaran::output(py, frame.source.as_deref(), planes)
    }
}

#[cfg(feature = "vulkan")]
#[derive(Clone)]
struct GpuPlane {
    shape: Shape,
    storage: Arc<goresan_vulkan::Plane>,
}

/// An image on a Vulkan device.
#[pyclass(module = "goresan.gpu", frozen)]
pub(crate) struct GpuFrame {
    #[cfg(feature = "vulkan")]
    device: goresan_vulkan::Device,
    #[pyo3(get)]
    pub(crate) bit_depth: u8,
    #[cfg(feature = "vulkan")]
    planes: Vec<GpuPlane>,
    #[cfg(feature = "vulkan")]
    source: Option<Arc<Py<PyAny>>>,
}

#[cfg(feature = "vulkan")]
impl GpuFrame {
    pub(crate) fn check_depth(&self, bit_depth: Option<u8>) -> PyResult<()> {
        if self.bit_depth == 32 && bit_depth.is_some() {
            return Err(PyValueError::new_err("omit bit_depth for float32 buffers"));
        }
        if bit_depth.is_some_and(|depth| depth != self.bit_depth) {
            return Err(PyValueError::new_err(
                "bit_depth does not match the uploaded frame",
            ));
        }
        Ok(())
    }

    pub(crate) fn integer_depth(&self) -> PyResult<u8> {
        if self.bit_depth == 32 {
            return Err(PyTypeError::new_err("expected integer samples"));
        }
        Ok(self.bit_depth)
    }

    pub(crate) fn classify(&self, model: &mangacolor::Model) -> PyResult<mangacolor::Prediction> {
        let plane = &self.planes[0];
        self.device
            .detect_color(model, &plane.storage, plane.shape.channels() as u32)
            .map_err(to_py_err)
    }

    pub(crate) fn histogram(&self, median: bool) -> PyResult<mangafilters::histogram::Histogram> {
        let plane = &self.planes[0];
        self.device
            .histogram(
                &plane.storage,
                plane.shape.channels() as u32,
                self.integer_depth()?,
                median,
            )
            .map_err(to_py_err)
    }

    pub(crate) fn deblur(&self, params: &mangafilters::deblur::Params) -> PyResult<Self> {
        use mangafilters::deblur::SampleFormat;

        let mut planes = self.planes.clone();
        let luma = &mut planes[0];
        let format = if self.bit_depth == 32 {
            SampleFormat::Float32
        } else {
            SampleFormat::Integer(u32::from(self.bit_depth))
        };
        luma.storage = Arc::new(
            self.device
                .deblur(&luma.storage, luma.shape.channels() as u32, format, params)
                .map_err(to_py_err)?,
        );
        Ok(Self {
            device: self.device.clone(),
            bit_depth: self.bit_depth,
            planes,
            source: self.source.clone(),
        })
    }

    pub(crate) fn map(&self, table: LookupTable) -> PyResult<Self> {
        if self.planes[0].shape.channels() == 4 {
            return Err(PyValueError::new_err(
                "Vulkan filters require Gray, RGB or YUV",
            ));
        }
        // As on the CPU, a gambaran YUV image has only its luma mapped.
        let mapped = if self.source.is_some() {
            1
        } else {
            self.planes.len()
        };
        let inputs: Vec<_> = self.planes[..mapped]
            .iter()
            .map(|plane| plane.storage.as_ref())
            .collect();
        let outputs = self
            .device
            .map(&inputs, &table.words())
            .map_err(to_py_err)?;
        let mut planes = self.planes.clone();
        for (plane, storage) in planes.iter_mut().zip(outputs) {
            plane.storage = Arc::new(storage);
        }
        Ok(Self {
            device: self.device.clone(),
            bit_depth: self.bit_depth,
            planes,
            source: self.source.clone(),
        })
    }
}

#[cfg(feature = "vulkan")]
fn to_py_err(error: goresan_vulkan::Error) -> PyErr {
    let message = error.to_string();
    match error {
        goresan_vulkan::Error::ColorModel(error) => crate::color::to_py_err(error),
        goresan_vulkan::Error::InvalidPlane
        | goresan_vulkan::Error::ColorFormat
        | goresan_vulkan::Error::CpuOnlyModel
        | goresan_vulkan::Error::WrongDevice
        | goresan_vulkan::Error::SampleFormat
        | goresan_vulkan::Error::DeblurSampleRange
        | goresan_vulkan::Error::DeblurParameters(_) => PyValueError::new_err(message),
        _ => PyRuntimeError::new_err(message),
    }
}

/// Report whether this build includes the Vulkan backend.
#[pyfunction]
fn vulkan_is_built() -> bool {
    cfg!(feature = "vulkan")
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Device>()?;
    module.add_class::<GpuFrame>()?;
    module.add_function(wrap_pyfunction!(vulkan_is_built, module)?)
}
