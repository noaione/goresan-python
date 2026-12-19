use std::mem::size_of_val;
use std::slice;

use mangafilters::histogram::Histogram;
use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyMemoryView, PyTuple};

use crate::gambaran;
use crate::pixels::Shape;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Format {
    U8,
    U16(u8),
    F32,
}

impl Format {
    pub(crate) fn depth(self) -> Option<u8> {
        match self {
            Self::U8 => Some(8),
            Self::U16(depth) => Some(depth),
            Self::F32 => None,
        }
    }

    pub(crate) fn integer_depth(self) -> PyResult<u8> {
        self.depth()
            .ok_or_else(|| PyTypeError::new_err("expected integer samples"))
    }
}

pub(crate) fn max_sample(depth: u8) -> u16 {
    (u16::MAX) >> (16 - depth)
}

pub(crate) enum Samples {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

pub(crate) struct Plane {
    pub(crate) shape: Shape,
    pub(crate) samples: Samples,
}

/// The first `kept` channels of every pixel in a packed image.
fn leading<T: Copy>(samples: &[T], channels: usize, kept: usize) -> Vec<T> {
    samples
        .chunks_exact(channels)
        .flat_map(|pixel| &pixel[..kept])
        .copied()
        .collect()
}

fn replace_leading<T: Copy>(samples: &mut [T], filtered: &[T], channels: usize, kept: usize) {
    for (pixel, filtered) in samples
        .chunks_exact_mut(channels)
        .zip(filtered.chunks_exact(kept))
    {
        pixel[..kept].copy_from_slice(filtered);
    }
}

/// Put filtered channels back beside the ones the filters left alone: the alpha
/// of gray or RGB, or everything but the lightness of Lab.
pub(crate) fn restore_channels<'py>(
    image: &Bound<'py, PyAny>,
    filtered: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let depth = gambaran::depth(image)?;
    let (mut full, _) = Plane::read(image, &[2, 3, 4], depth, true)?;
    let (filtered, _) = Plane::read(filtered, &[1, 3], depth, true)?;
    let channels = full.shape.channels();
    let kept = filtered.shape.channels();
    match (&mut full.samples, &filtered.samples) {
        (Samples::U8(full), Samples::U8(new)) => replace_leading(full, new, channels, kept),
        (Samples::U16(full), Samples::U16(new)) => replace_leading(full, new, channels, kept),
        (Samples::F32(full), Samples::F32(new)) => replace_leading(full, new, channels, kept),
        _ => return Err(PyTypeError::new_err("filtered and kept samples differ")),
    }
    full.into_python(image.py())
}

impl Plane {
    fn keep_leading(&mut self, kept: usize) {
        let channels = self.shape.channels();
        match &mut self.samples {
            Samples::U8(samples) => *samples = leading(samples, channels, kept),
            Samples::U16(samples) => *samples = leading(samples, channels, kept),
            Samples::F32(samples) => *samples = leading(samples, channels, kept),
        }
        self.shape = self.shape.with_channels(kept);
    }

    fn read(
        object: &Bound<'_, PyAny>,
        channels: &[usize],
        bit_depth: Option<u8>,
        allow_float: bool,
    ) -> PyResult<(Self, Format)> {
        let buffer = PyUntypedBuffer::get(object)
            .map_err(|_| PyTypeError::new_err("expected a decoded image buffer"))?;
        let shape = Shape::read(&buffer, channels)?;
        let py = object.py();
        let (samples, format) = if let Ok(buffer) = buffer.as_typed::<u8>() {
            if bit_depth.is_some_and(|depth| depth != 8) {
                return Err(PyValueError::new_err("uint8 buffers require bit_depth=8"));
            }
            (Samples::U8(buffer.to_vec(py)?), Format::U8)
        } else if let Ok(buffer) = buffer.as_typed::<u16>() {
            let Some(depth @ 9..=16) = bit_depth else {
                return Err(PyValueError::new_err(
                    "uint16 buffers require bit_depth between 9 and 16",
                ));
            };
            (Samples::U16(buffer.to_vec(py)?), Format::U16(depth))
        } else if let (true, Ok(buffer)) = (allow_float, buffer.as_typed::<f32>()) {
            if bit_depth.is_some() {
                return Err(PyValueError::new_err("omit bit_depth for float32 buffers"));
            }
            (Samples::F32(buffer.to_vec(py)?), Format::F32)
        } else {
            return Err(PyTypeError::new_err(if allow_float {
                "expected a native-endian uint8, uint16, or float32 buffer"
            } else {
                "expected a native-endian uint8 or uint16 buffer"
            }));
        };
        Ok((Self { shape, samples }, format))
    }

    fn into_python(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        let (bytes, code) = match &self.samples {
            Samples::U8(samples) => (samples.as_slice(), "B"),
            Samples::U16(samples) => (u16_bytes(samples), "H"),
            Samples::F32(samples) => (f32_bytes(samples), "f"),
        };
        let owner = PyBytes::new(py, bytes);
        shaped_view(&owner, self.shape, code)
    }
}

pub(crate) fn shaped_view<'py>(
    owner: &Bound<'py, PyBytes>,
    shape: Shape,
    code: &str,
) -> PyResult<Bound<'py, PyAny>> {
    PyMemoryView::from(owner.as_any())?.call_method1("cast", (code, shape.dimensions()))
}

pub(crate) fn u16_bytes(samples: &[u16]) -> &[u8] {
    // SAFETY: initialized u16 samples have no padding and the slice keeps them alive.
    unsafe { slice::from_raw_parts(samples.as_ptr().cast(), size_of_val(samples)) }
}

pub(crate) fn f32_bytes(samples: &[f32]) -> &[u8] {
    // SAFETY: initialized f32 samples have no padding and the slice keeps them alive.
    unsafe { slice::from_raw_parts(samples.as_ptr().cast(), size_of_val(samples)) }
}

enum Planes {
    Packed(Plane),
    Yuv([Plane; 3]),
}

pub(crate) struct Frame {
    planes: Planes,
    pub(crate) format: Format,
    /// Set when the input was a gambaran image, so the output is one too.
    pub(crate) source: Option<Py<PyAny>>,
}

impl Frame {
    pub(crate) fn read(
        image: &Bound<'_, PyAny>,
        bit_depth: Option<u8>,
        allow_float: bool,
    ) -> PyResult<Self> {
        Self::read_with_channels(image, bit_depth, allow_float, &[1, 3])
    }

    pub(crate) fn read_with_channels(
        image: &Bound<'_, PyAny>,
        bit_depth: Option<u8>,
        allow_float: bool,
        packed_channels: &[usize],
    ) -> PyResult<Self> {
        if gambaran::is_image(image)? {
            return Self::read_image(image, bit_depth, allow_float);
        }
        let (planes, format) = if let Ok(tuple) = image.cast::<PyTuple>() {
            let (y, u, v): (Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>) =
                tuple.extract()?;
            let (y, format) = Plane::read(&y, &[1], bit_depth, allow_float)?;
            let (u, u_format) = Plane::read(&u, &[1], bit_depth, allow_float)?;
            let (v, v_format) = Plane::read(&v, &[1], bit_depth, allow_float)?;
            if format != u_format || format != v_format {
                return Err(PyValueError::new_err(
                    "YUV planes must have the same sample format",
                ));
            }
            if (u.shape.width, u.shape.height) != (v.shape.width, v.shape.height)
                || u.shape.width > y.shape.width
                || u.shape.height > y.shape.height
            {
                return Err(PyValueError::new_err(
                    "YUV chroma planes must have matching dimensions within luma dimensions",
                ));
            }
            (Planes::Yuv([y, u, v]), format)
        } else {
            let (plane, format) = Plane::read(image, packed_channels, bit_depth, allow_float)?;
            (Planes::Packed(plane), format)
        };
        Ok(Self {
            planes,
            format,
            source: None,
        })
    }

    /// Read a gambaran image, keeping what is needed to return one.
    fn read_image(
        image: &Bound<'_, PyAny>,
        bit_depth: Option<u8>,
        allow_float: bool,
    ) -> PyResult<Self> {
        gambaran::check_depth(image, bit_depth)?;
        let image = gambaran::colour(image)?;
        let depth = gambaran::depth(&image)?;
        let mode = gambaran::mode(&image)?;
        let mut frame = if mode.starts_with("YUV") {
            let planes = image.getattr("planes")?;
            let colour = PyTuple::new(
                image.py(),
                [
                    planes.get_item(0)?,
                    planes.get_item(1)?,
                    planes.get_item(2)?,
                ],
            )?;
            Self::read(colour.as_any(), depth, allow_float)?
        } else {
            let (mut plane, format) = Plane::read(&image, &[1, 2, 3, 4], depth, allow_float)?;
            match mode.as_str() {
                "LA" | "RGBA" => plane.keep_leading(plane.shape.channels() - 1),
                "LAB" | "LABA" => plane.keep_leading(1),
                _ => {}
            }
            Self {
                planes: Planes::Packed(plane),
                format,
                source: None,
            }
        };
        frame.source = Some(image.unbind());
        Ok(frame)
    }

    pub(crate) fn is_yuv(&self) -> bool {
        matches!(self.planes, Planes::Yuv(_))
    }

    pub(crate) fn luma_source(&self) -> &Plane {
        match &self.planes {
            Planes::Packed(plane) | Planes::Yuv([plane, ..]) => plane,
        }
    }

    pub(crate) fn planes_mut(&mut self) -> &mut [Plane] {
        match &mut self.planes {
            Planes::Packed(plane) => slice::from_mut(plane),
            Planes::Yuv(planes) => planes,
        }
    }

    /// The planes a lookup table applies to. Mapping the chroma of an image would
    /// tint it, so only its luma is mapped; plane tuples map every plane.
    fn mapped_planes(&mut self) -> &mut [Plane] {
        let luma_only = self.source.is_some();
        let planes = self.planes_mut();
        if luma_only { &mut planes[..1] } else { planes }
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn planes(&self) -> &[Plane] {
        match &self.planes {
            Planes::Packed(plane) => slice::from_ref(plane),
            Planes::Yuv(planes) => planes,
        }
    }

    pub(crate) fn into_python(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        let planes = match self.planes {
            Planes::Packed(plane) => vec![plane.into_python(py)?],
            Planes::Yuv([y, u, v]) => {
                vec![y.into_python(py)?, u.into_python(py)?, v.into_python(py)?]
            }
        };
        gambaran::output(py, self.source.as_ref(), planes)
    }

    pub(crate) fn histogram(&self, median_filter: bool) -> PyResult<Histogram> {
        let depth = self.format.integer_depth()?;
        let max = max_sample(depth);
        let plane = self.luma_source();
        let Shape { width, height, .. } = plane.shape;
        let channels = plane.shape.channels();

        let histogram = match &plane.samples {
            Samples::U8(samples) if channels == 1 && !median_filter => {
                Histogram::from_plane(samples, width, width, height)
            }
            Samples::U8(samples) if channels == 3 && !median_filter => {
                Histogram::from_rgb_interleaved(samples, width * 3, width, height)
            }
            Samples::U16(samples) if channels == 1 && !median_filter => {
                Histogram::from_u16_plane(u16_bytes(samples), width * 2, width, height, max)
            }
            Samples::U16(samples) if channels == 3 && !median_filter => {
                Histogram::from_rgb_u16_interleaved(samples, width * 3, width, height, max)
            }
            Samples::U8(samples) => count_luma(width, height, max, median_filter, |index| {
                if channels == 1 {
                    u16::from(samples[index])
                } else {
                    let index = index * 3;
                    u16::from(mangafilters::luma::luma(
                        samples[index],
                        samples[index + 1],
                        samples[index + 2],
                    ))
                }
            }),
            Samples::U16(samples) => count_luma(width, height, max, median_filter, |index| {
                if channels == 1 {
                    samples[index]
                } else {
                    let index = index * 3;
                    mangafilters::luma::luma_u16(
                        samples[index],
                        samples[index + 1],
                        samples[index + 2],
                    )
                }
            }),
            Samples::F32(_) => return Err(PyTypeError::new_err("expected integer samples")),
        };
        histogram.ok_or_else(|| PyMemoryError::new_err("could not allocate the image histogram"))
    }

    pub(crate) fn map_u8(&mut self, table: &[u8; 256]) {
        for plane in self.mapped_planes() {
            if let Samples::U8(samples) = &mut plane.samples {
                for sample in samples {
                    *sample = table[usize::from(*sample)];
                }
            }
        }
    }

    pub(crate) fn map_u16(&mut self, table: &[u16]) {
        let max = table.len() - 1;
        for plane in self.mapped_planes() {
            if let Samples::U16(samples) = &mut plane.samples {
                for sample in samples {
                    *sample = table[usize::from(*sample).min(max)];
                }
            }
        }
    }
}

/// The luminance source for histogram-based CPU and Vulkan filters.
pub(crate) enum HistogramInput {
    Cpu(Frame),
    #[cfg(feature = "vulkan")]
    Gpu(Py<crate::gpu::GpuFrame>),
}

impl HistogramInput {
    pub(crate) fn read(image: &Bound<'_, PyAny>, bit_depth: Option<u8>) -> PyResult<Self> {
        #[cfg(feature = "vulkan")]
        if let Ok(frame) = image.cast::<crate::gpu::GpuFrame>() {
            frame.get().check_depth(bit_depth)?;
            frame.get().integer_depth()?;
            return Ok(Self::Gpu(frame.clone().unbind()));
        }
        if gambaran::is_image(image)? {
            gambaran::check_depth(image, bit_depth)?;
            let mut page = gambaran::colour(image)?;
            // Analysis only reads luma, so the chroma planes are left alone.
            if gambaran::mode(&page)?.starts_with("YUV") {
                let luma = page.getattr("planes")?.get_item(0)?;
                return Frame::read(&luma, gambaran::depth(&page)?, false).map(Self::Cpu);
            }
            if gambaran::depth(&page)?.is_none() {
                page = gambaran::to_integer(&page)?;
            }
            return Frame::read(&page, None, false).map(Self::Cpu);
        }
        Frame::read(image, bit_depth, false).map(Self::Cpu)
    }

    pub(crate) fn count(&self, median: bool) -> PyResult<(Histogram, u8)> {
        match self {
            Self::Cpu(frame) => Ok((frame.histogram(median)?, frame.format.integer_depth()?)),
            #[cfg(feature = "vulkan")]
            Self::Gpu(frame) => Ok((frame.get().histogram(median)?, frame.get().integer_depth()?)),
        }
    }
}

fn count_luma(
    width: usize,
    height: usize,
    max: u16,
    median_filter: bool,
    sample: impl Fn(usize) -> u16,
) -> Option<Histogram> {
    if median_filter {
        return mangafilters::median::histogram(width, height, max, |x, y| sample(y * width + x));
    }
    let pixels = width * height;
    let bins = usize::from(max) + 1;
    let mut counts = Vec::new();
    counts.try_reserve_exact(bins).ok()?;
    counts.resize(bins, 0);
    for index in 0..pixels {
        counts[usize::from(sample(index).min(max))] += 1;
    }
    Histogram::from_counts_for_range(counts, pixels as u64, max)
}
