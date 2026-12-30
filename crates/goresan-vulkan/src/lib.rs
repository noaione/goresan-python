//! Headless Vulkan runtime for keeping decoded pages resident between filters.

mod color;
mod deblur;
mod histogram;
mod runtime;

use std::sync::Arc;

use ash::vk;
use runtime::{Buffer, Core, Runtime};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("could not load Vulkan: {0}")]
    Loader(#[from] ash::LoadingError),
    #[error("Vulkan returned {0}")]
    Vulkan(#[from] vk::Result),
    #[error("no Vulkan 1.1 compute device at index {0}")]
    NoDevice(usize),
    #[error("no Vulkan memory type satisfies {0:?}")]
    MemoryType(vk::MemoryPropertyFlags),
    #[error("invalid Vulkan plane dimensions or buffer length")]
    InvalidPlane,
    #[error("the plane is too large for the Vulkan device's storage buffer range")]
    PlaneLimit,
    #[error("the plane belongs to a different Vulkan device")]
    WrongDevice,
    #[error("Vulkan color detection requires packed uint8 RGB or RGBA")]
    ColorFormat,
    #[error("OGSOX v2 runs on the CPU only; pass decoded pixels instead of a Vulkan frame")]
    CpuOnlyModel,
    #[error(transparent)]
    ColorModel(#[from] mangacolor::Error),
    #[error("the Vulkan color resources are unavailable after a previous failure")]
    ColorResources,
    #[error("unsupported Vulkan sample format")]
    SampleFormat,
    #[error("RGB samples must be within the deblur sample range")]
    DeblurSampleRange,
    #[error("{0}")]
    DeblurParameters(&'static str),
    #[error("the lookup table is empty or contains values outside the sample format")]
    InvalidTable,
    #[error("the Vulkan command pool is unavailable after a previous failure")]
    CommandPool,
    #[error("the Vulkan buffer mapping is unavailable after a previous failure")]
    Mapping,
    #[error("invalid embedded Vulkan shader: {0}")]
    Shader(std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone)]
pub struct Device(Arc<Runtime>);

impl Device {
    pub fn new(device_index: usize) -> Result<Self> {
        Ok(Self(Arc::new(Runtime::new(device_index)?)))
    }

    pub fn name(&self) -> &str {
        &self.0.core.name
    }

    /// Upload a tightly packed plane of one-, two-, or four-byte little-endian samples.
    pub fn upload(
        &self,
        data: &[u8],
        width: usize,
        height: usize,
        sample_bytes: u32,
    ) -> Result<Plane> {
        let layout = Layout::new(&self.0.core, width, height, sample_bytes)?;
        if data.len() != layout.packed_size() {
            return Err(Error::InvalidPlane);
        }
        let mut buffer = Buffer::plane(&self.0.core, layout.size)?;
        if buffer.is_direct() {
            buffer.write_rows(data, layout)?;
        } else {
            let mut staging = Buffer::staging(&self.0.core, layout.size, false)?;
            staging.write_rows(data, layout)?;
            self.0.copy(&staging, &buffer, false)?;
        }
        Ok(Plane { buffer, layout })
    }

    pub fn download(&self, plane: &Plane) -> Result<Vec<u8>> {
        let layout = plane.layout;
        self.read_plane(plane, |bytes| layout.unpack(bytes))
    }

    /// Read a plane into a tightly packed byte buffer owned by the caller.
    pub fn download_into(&self, plane: &Plane, output: &mut [u8]) -> Result<()> {
        let layout = plane.layout;
        if output.len() != layout.packed_size() {
            return Err(Error::InvalidPlane);
        }
        self.read_plane(plane, |bytes| {
            if layout.pitch == layout.row_bytes {
                output.copy_from_slice(bytes);
            } else {
                for (output, row) in output
                    .chunks_exact_mut(layout.row_bytes as usize)
                    .zip(layout.rows(bytes))
                {
                    output.copy_from_slice(row);
                }
            }
        })
    }

    fn read_plane<T>(&self, plane: &Plane, read: impl FnOnce(&[u8]) -> T) -> Result<T> {
        self.check_device(plane)?;
        if plane.buffer.is_direct() {
            return plane.buffer.read(read);
        }
        let staging = Buffer::staging(&self.0.core, plane.layout.size, true)?;
        self.0.copy(&plane.buffer, &staging, true)?;
        staging.read(read)
    }

    /// Apply one lookup table to each plane without reading pixels back to the host.
    pub fn map(&self, planes: &[&Plane], table: &[u32]) -> Result<Vec<Plane>> {
        let Some(first) = planes.first() else {
            return Err(Error::InvalidPlane);
        };
        let max = match first.layout.sample_bytes {
            1 => 255,
            2 => 65_535,
            _ => return Err(Error::SampleFormat),
        };
        if table.is_empty()
            || table.len() > max + 1
            || table.iter().any(|&sample| sample as usize > max)
            || planes
                .iter()
                .any(|p| p.layout.sample_bytes != first.layout.sample_bytes)
        {
            return Err(Error::InvalidTable);
        }
        for plane in planes {
            self.check_device(plane)?;
        }
        self.0.map(planes, table)
    }

    fn check_device(&self, plane: &Plane) -> Result<()> {
        if Arc::ptr_eq(&self.0.core, &plane.buffer.core) {
            Ok(())
        } else {
            Err(Error::WrongDevice)
        }
    }
}

/// An immutable device-resident plane.
pub struct Plane {
    buffer: Buffer,
    layout: Layout,
}

impl Plane {
    /// Number of bytes in this plane after removing row padding.
    pub fn byte_len(&self) -> usize {
        self.layout.packed_size()
    }
}

#[derive(Clone, Copy)]
struct Layout {
    width: u32,
    height: u32,
    pitch: u32,
    row_bytes: u32,
    sample_bytes: u32,
    size: u64,
}

impl Layout {
    fn new(core: &Core, width: usize, height: usize, sample_bytes: u32) -> Result<Self> {
        let (width, height) = (
            u32::try_from(width).map_err(|_| Error::InvalidPlane)?,
            u32::try_from(height).map_err(|_| Error::InvalidPlane)?,
        );
        if width == 0 || height == 0 || !matches!(sample_bytes, 1 | 2 | 4) {
            return Err(Error::InvalidPlane);
        }
        let row_bytes = width.checked_mul(sample_bytes).ok_or(Error::PlaneLimit)?;
        // Each invocation owns whole words, including at odd-width row boundaries.
        let pitch = row_bytes.checked_add(3).ok_or(Error::PlaneLimit)? & !3;
        let size = u64::from(pitch) * u64::from(height);
        if size > u64::from(core.max_storage_size) || size > isize::MAX as u64 {
            return Err(Error::PlaneLimit);
        }
        Ok(Self {
            width,
            height,
            pitch,
            row_bytes,
            sample_bytes,
            size,
        })
    }

    fn pixel_width(self, channels: u32) -> Result<u32> {
        if !matches!(channels, 1 | 3) || !self.width.is_multiple_of(channels) {
            return Err(Error::InvalidPlane);
        }
        Ok(self.width / channels)
    }

    fn packed_size(self) -> usize {
        self.height as usize * self.row_bytes as usize
    }

    fn unpack(self, padded: &[u8]) -> Vec<u8> {
        if self.pitch == self.row_bytes {
            return padded.to_vec();
        }
        let mut pixels = Vec::with_capacity(self.packed_size());
        for row in self.rows(padded) {
            pixels.extend_from_slice(row);
        }
        pixels
    }

    fn rows(self, padded: &[u8]) -> impl Iterator<Item = &[u8]> {
        padded
            .chunks_exact(self.pitch as usize)
            .map(move |row| &row[..self.row_bytes as usize])
    }
}
