use std::borrow::Cow;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use lzma_rust2::XzReader;

use crate::lookup::MASK_ELEMENTS;
use crate::weights::{
    self, OGSOV_CLASSIFIER_BYTES, OGSOV_CLASSIFIERS, OGSOV_MAGIC, OGSOV_VERSION, OGSOX_HEAD_FLOATS,
    OGSOX_HEADS, OGSOX_MAGIC, OGSOX_V2_FLOATS, OGSOX_V2_MAGIC, OGSOX_V2_VERSION, OGSOX_VERSION,
};
use crate::{Error, OgsovModel, OgsoxModel, OgsoxV2Model, Result};

const CONTAINER_MAGIC: &[u8; 4] = b"MCLR";
const CONTAINER_VERSION: u32 = 1;
const CONTAINER_HEADER_BYTES: usize = 8;
const MODEL_HEADER_BYTES: usize = 12;
const OGSOV_PARAMETER_BYTES: usize = OGSOV_CLASSIFIERS * OGSOV_CLASSIFIER_BYTES;
const OGSOX_PARAMETER_BYTES: usize = OGSOX_HEADS * OGSOX_HEAD_FLOATS * 4;
// A run count, followed by at most one run per entry plus a leading empty run.
const MAX_LOOKUP_BYTES: usize = (MASK_ELEMENTS + 2) * 4;
const MAX_FILE_BYTES: usize =
    CONTAINER_HEADER_BYTES + MODEL_HEADER_BYTES + OGSOV_PARAMETER_BYTES + MAX_LOOKUP_BYTES;
const XZ_MEMORY_LIMIT_KIB: u32 = 16 * 1024;

/// A loaded model. The packed file identifies its family and revision.
#[derive(Debug)]
pub enum Model {
    Ogsov(OgsovModel),
    Ogsox(OgsoxModel),
    OgsoxV2(Box<OgsoxV2Model>),
}

impl Model {
    /// Read one self-contained `.mclrpack` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let io_error = |error: std::io::Error| {
            Error::asset("Color model", format!("{}: {error}", path.display()))
        };
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(io_error)?
            .take(MAX_FILE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(io_error)?;

        Self::from_bytes(&bytes).map_err(|error| match error {
            Error::Asset { asset, detail } => {
                Error::asset(asset, format!("{}: {detail}", path.display()))
            }
            error => error,
        })
    }

    /// Load one model from its packed representation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (magic, rest) = bytes
            .split_first_chunk::<4>()
            .ok_or_else(|| Error::asset("Color model", "truncated MCLR header"))?;
        if magic != CONTAINER_MAGIC {
            return Err(Error::asset("Color model", "expected MCLR magic"));
        }
        let (version, model) = rest
            .split_first_chunk::<4>()
            .ok_or_else(|| Error::asset("Color model", "truncated MCLR header"))?;
        let version = u32::from_le_bytes(*version);
        if version != CONTAINER_VERSION {
            return Err(Error::asset(
                "Color model",
                format!("unsupported MCLR container version {version}"),
            ));
        }
        match model.get(..4) {
            Some(magic) if magic == OGSOV_MAGIC => {
                let data = unpack(
                    "OGSOV",
                    model,
                    OGSOV_VERSION,
                    OGSOV_PARAMETER_BYTES,
                    MAX_LOOKUP_BYTES,
                )?;
                weights::load_ogsov("OGSOV", &data).map(Self::Ogsov)
            }
            Some(magic) if magic == OGSOX_MAGIC => {
                let data = unpack(
                    "OGSOX",
                    model,
                    OGSOX_VERSION,
                    OGSOX_PARAMETER_BYTES,
                    MAX_LOOKUP_BYTES,
                )?;
                weights::load_ogsox("OGSOX", &data).map(Self::Ogsox)
            }
            Some(magic) if magic == OGSOX_V2_MAGIC => {
                let data = unpack("OGSOX v2", model, OGSOX_V2_VERSION, OGSOX_V2_FLOATS * 4, 0)?;
                weights::load_ogsox_v2("OGSOX v2", &data)
                    .map(|model| Self::OgsoxV2(Box::new(model)))
            }
            _ => Err(Error::asset(
                "Color model",
                "expected OGSV, OGSX or OGX2 magic",
            )),
        }
    }

    /// The model family name.
    pub fn family(&self) -> &'static str {
        match self {
            Self::Ogsov(_) => "OGSOV",
            Self::Ogsox(_) | Self::OgsoxV2(_) => "OGSOX",
        }
    }

    /// The revision within the model family.
    pub fn revision(&self) -> u32 {
        match self {
            Self::Ogsov(_) | Self::Ogsox(_) => 1,
            Self::OgsoxV2(_) => 2,
        }
    }
}

fn unpack<'a>(
    family: &'static str,
    bytes: &'a [u8],
    raw_version: u32,
    parameter_bytes: usize,
    max_lookup_bytes: usize,
) -> Result<Cow<'a, [u8]>> {
    let error = |detail: &str| Error::asset(family, detail);
    let max_body_bytes = parameter_bytes + max_lookup_bytes;
    if bytes.len() > MODEL_HEADER_BYTES + max_body_bytes {
        return Err(error("model file is too large"));
    }
    let (header, stream) = bytes
        .split_at_checked(MODEL_HEADER_BYTES)
        .ok_or_else(|| error("truncated model header"))?;
    let [magic, version, min_spread] = header.as_chunks::<4>().0 else {
        unreachable!("model headers have three fields");
    };
    let version = u32::from_le_bytes(*version);
    if version == raw_version {
        return Ok(Cow::Borrowed(bytes));
    }
    if version != raw_version + 1 {
        return Err(Error::asset(
            family,
            format!("unsupported model layout version {version}"),
        ));
    }

    let mut decoder = XzReader::new_mem_limit(stream, false, XZ_MEMORY_LIMIT_KIB);
    let mut body = Vec::new();
    decoder
        .by_ref()
        .take(max_body_bytes as u64 + 1)
        .read_to_end(&mut body)
        .map_err(|err| Error::asset(family, format!("invalid compressed payload: {err}")))?;
    if body.len() > max_body_bytes {
        return Err(error("decompressed payload is too large"));
    }
    if !decoder.into_inner().is_empty() {
        return Err(error("trailing bytes after compressed payload"));
    }
    let (planes, lookup) = body
        .split_at_checked(parameter_bytes)
        .ok_or_else(|| error("truncated parameter bytes"))?;

    let mut raw = Vec::with_capacity(MODEL_HEADER_BYTES + body.len());
    raw.extend_from_slice(magic);
    raw.extend_from_slice(&raw_version.to_le_bytes());
    raw.extend_from_slice(min_spread);
    let weights = parameter_bytes / 4;
    let (low, high) = planes.split_at(2 * weights);
    let (low, mid) = low.split_at(weights);
    let (fraction_sign, exponent) = high.split_at(weights);
    for index in 0..weights {
        let fraction_sign = fraction_sign[index];
        let exponent = exponent[index];
        raw.extend_from_slice(&[
            low[index],
            mid[index],
            (fraction_sign & 0x7f) | ((exponent & 1) << 7),
            (fraction_sign & 0x80) | (exponent >> 1),
        ]);
    }
    raw.extend_from_slice(lookup);
    Ok(Cow::Owned(raw))
}
