//! The three OGSOX v2 backbones and the page head, over `H x W x C` tensors.
//!
//! Names follow the exported graphs: `avx8`, `turbo` and `struct_v2`.  Each
//! turns one tile into an embedding and a logit; the head pools those over the
//! page.

use std::ops::Range;

use crate::error::Result;
use crate::math::{dense_transposed, dot, layer_norm, relu_in_place, tanh_in_place};
use crate::ogsox::LAYER_NORM_EPSILON;
use crate::weights::{Reader, transpose};

use super::simd;

/// Tiles are 64x64 blocks of 4x4 pixels.
pub(super) const TILE_BLOCKS: usize = 64;
pub(super) const TILE_CELLS: usize = TILE_BLOCKS * TILE_BLOCKS;
/// `struct_v2`, `turbo` and `avx8` embeddings, each followed by its logit.
pub const VECTOR: usize = 33 + 65 + 33;
/// How many calibrated folds vote on a page.
pub const FOLDS: usize = 5;

const CELL_WEIGHT: f32 = 1.0 / TILE_CELLS as f32;
pub(super) const INV_255: f32 = 1.0 / 255.0;
pub(super) const INV_4080: f32 = 1.0 / (16.0 * 255.0);

/// The reductions of one 4x4 pixel block that the backbones share.
///
/// Packed to exactly 128 bytes (two cache lines): the block sums and
/// differences are exact small integers converted to `f32` when read.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(super) struct StemBlock {
    pub avx8_max: [f32; 8],
    pub avx8_mean: [f32; 8],
    pub struct_max: [f32; 8],
    /// In the order the networks read them, so [`Self::scaled`] vectorizes.
    /// With `d` the channel differences `(r - g, g - b, r - b)`:
    /// - the sum of the 16 pixel values per channel, in `0..=4080`;
    /// - the largest and the smallest `d`;
    /// - the largest `|max(d) + min(d)|` among the four 2x2 quarters.
    pub small: [[i16; 3]; 4],
    /// The colour of a block whose 16 pixels are identical.
    pub solid: Option<[u8; 3]>,
    pub green_range: u8,
}

const _: () = assert!(std::mem::size_of::<StemBlock>() == 128);

/// The part of a [`StemBlock`] that is about its colours alone.
#[derive(Clone, Copy, Default)]
pub(super) struct Facts {
    small: [[i16; 3]; 4],
    pub solid: Option<[u8; 3]>,
    green_range: u8,
}

impl Facts {
    /// `small` as `(mean_rgb, max_d, min_d, quarter_mid)` over unit pixels.
    #[inline]
    fn scaled(&self) -> [f32; 12] {
        let small = self.small.as_flattened();
        std::array::from_fn(|i| f32::from(small[i]) * if i < 3 { INV_4080 } else { INV_255 })
    }
}

/// Rows of 64 reduced blocks, split by reader so each backbone streams only
/// the bytes it needs.
#[derive(Default)]
pub(super) struct Blocks {
    facts: Vec<Facts>,
    /// The input channels of `avx8`: largest stem outputs, then their mean.
    avx8: Vec<[f32; 16]>,
    avx8_mean: Vec<[f32; 8]>,
    struct_max: Vec<[f32; 8]>,
}

impl Blocks {
    pub(super) fn resize(&mut self, count: usize) {
        self.facts.resize(count, Facts::default());
        self.avx8.resize(count, [0.0; 16]);
        self.avx8_mean.resize(count, [0.0; 8]);
        self.struct_max.resize(count, [0.0; 8]);
    }

    pub(super) fn store(&mut self, at: usize, blocks: &[StemBlock], avx8_stem: &Stem) {
        let range = at..at + blocks.len();
        simd::avx8_stem_row(
            blocks,
            avx8_stem,
            self.avx8[range.clone()].as_flattened_mut(),
        );
        for (((block, facts), mean), max) in blocks
            .iter()
            .zip(&mut self.facts[range.clone()])
            .zip(&mut self.avx8_mean[range.clone()])
            .zip(&mut self.struct_max[range])
        {
            *facts = Facts {
                small: block.small,
                solid: block.solid,
                green_range: block.green_range,
            };
            *mean = block.avx8_mean;
            *max = block.struct_max;
        }
    }

    /// Copy blocks from `source`, starting at `from`, to `at`.
    pub(super) fn copy_from(&mut self, at: usize, source: &Self, from: Range<usize>) {
        let to = at..at + from.len();
        self.facts[to.clone()].copy_from_slice(&source.facts[from.clone()]);
        self.avx8[to.clone()].copy_from_slice(&source.avx8[from.clone()]);
        self.avx8_mean[to.clone()].copy_from_slice(&source.avx8_mean[from.clone()]);
        self.struct_max[to].copy_from_slice(&source.struct_max[from]);
    }

    pub(super) fn copy_within(&mut self, from: Range<usize>, at: usize) {
        self.facts.copy_within(from.clone(), at);
        self.avx8.copy_within(from.clone(), at);
        self.avx8_mean.copy_within(from.clone(), at);
        self.struct_max.copy_within(from, at);
    }

    /// The first 64 rows.
    pub(super) fn tile(&self) -> Tile<'_> {
        std::array::from_fn(|y| {
            let range = y * TILE_BLOCKS..(y + 1) * TILE_BLOCKS;
            BlockRow {
                facts: &self.facts[range.clone()],
                avx8: self.avx8[range.clone()].as_flattened(),
                avx8_mean: &self.avx8_mean[range.clone()],
                struct_max: &self.struct_max[range],
            }
        })
    }
}

/// 64 blocks side by side.
#[derive(Clone, Copy)]
pub(super) struct BlockRow<'a> {
    pub facts: &'a [Facts],
    avx8: &'a [f32],
    avx8_mean: &'a [[f32; 8]],
    struct_max: &'a [[f32; 8]],
}

/// 64 borrowed rows of 64 blocks each.
pub(super) type Tile<'a> = [BlockRow<'a>; TILE_BLOCKS];

/// Statistics over a tile's blocks, from exact integer sums.
pub(super) struct Moments {
    mean_rgb: [f32; 3],
    var_rgb: [f32; 3],
    mean_d: [f32; 3],
    var_d: [f32; 3],
    /// Mean of `max_d - min_d`.
    range_d: [f32; 3],
}

impl Moments {
    pub(super) fn new(tile: &Tile<'_>) -> Self {
        let mut sums = [0i64; 6];
        let mut squares = [0i64; 6];
        let mut ranges = [0i32; 3];
        for row in tile {
            // One plane per value, so the sums vectorize.
            let mut planes = [[0i16; TILE_BLOCKS]; 6];
            for (x, facts) in row.facts.iter().enumerate() {
                let [[red, green, blue], max_d, min_d, _] = facts.small;
                let values = [red, green, blue, red - green, green - blue, red - blue];
                for (plane, value) in planes.iter_mut().zip(values) {
                    plane[x] = value;
                }
                for i in 0..3 {
                    ranges[i] += i32::from(max_d[i] - min_d[i]);
                }
            }
            for (i, plane) in planes.iter().enumerate() {
                // 64 squares of at most 4080 fit in `i32`.
                let square = |&value: &i16| i32::from(value) * i32::from(value);
                sums[i] += i64::from(plane.iter().map(|&value| i32::from(value)).sum::<i32>());
                squares[i] += i64::from(plane.iter().map(square).sum::<i32>());
            }
        }
        const CELLS: i64 = TILE_CELLS as i64;
        let mean = |i: usize| sums[i] as f32 * (INV_4080 * CELL_WEIGHT);
        let variance = |i: usize| {
            let scaled = CELLS * squares[i] - sums[i] * sums[i];
            (scaled as f64 / (CELLS * CELLS * 4080 * 4080) as f64) as f32
        };
        Self {
            mean_rgb: std::array::from_fn(mean),
            var_rgb: std::array::from_fn(variance),
            mean_d: std::array::from_fn(|i| mean(i + 3)),
            var_d: std::array::from_fn(|i| variance(i + 3)),
            range_d: ranges.map(|sum| sum as f32 * (INV_255 * CELL_WEIGHT)),
        }
    }
}

/// A 3 to 8 channel 1x1 convolution, kept per input channel.
#[derive(Debug, Clone)]
pub(super) struct Stem {
    weight: [[f32; 8]; 3],
    bias: [f32; 8],
}

impl Stem {
    pub(super) fn read(reader: &mut Reader) -> Result<Self> {
        let weight = reader.floats(24)?;
        let bias = reader.floats(8)?;
        Ok(Self {
            weight: std::array::from_fn(|i| std::array::from_fn(|o| weight[o * 3 + i])),
            bias: std::array::from_fn(|o| bias[o]),
        })
    }

    #[inline]
    pub(super) fn eval(&self, [r, g, b]: [f32; 3]) -> [f32; 8] {
        let [wr, wg, wb] = &self.weight;
        std::array::from_fn(|o| self.bias[o] + r * wr[o] + g * wg[o] + b * wb[o])
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[inline]
    pub(super) fn weights(&self) -> (&[[f32; 8]; 3], &[f32; 8]) {
        (&self.weight, &self.bias)
    }
}

/// A linear layer or 1x1 convolution, in the layout `dense_transposed` reads.
#[derive(Debug, Clone)]
struct Dense {
    inputs: usize,
    outputs: usize,
    weight: Box<[f32]>,
    bias: Box<[f32]>,
}

impl Dense {
    fn read(reader: &mut Reader, inputs: usize, outputs: usize) -> Result<Self> {
        Ok(Self {
            inputs,
            outputs,
            weight: transpose(&reader.floats(outputs * inputs)?, outputs, inputs),
            bias: reader.floats(outputs)?,
        })
    }

    fn apply(&self, x: &[f32], out: &mut [f32]) {
        dense_transposed(x, &self.weight, self.outputs, self.inputs, &self.bias, out);
    }

    fn eval<const N: usize>(&self, x: &[f32]) -> [f32; N] {
        let mut out = [0.0; N];
        self.apply(x, &mut out);
        out
    }

    /// Apply to every pixel with an explicit bias, then ReLU.
    fn conv_relu_with_bias(&self, input: &[f32], bias: &[f32], out: &mut [f32]) {
        simd::conv_relu(input, &self.weight, self.outputs, self.inputs, bias, out);
    }
}

#[derive(Debug, Clone)]
struct LayerNorm {
    scale: Box<[f32]>,
    bias: Box<[f32]>,
}

impl LayerNorm {
    fn read(reader: &mut Reader, width: usize) -> Result<Self> {
        Ok(Self {
            scale: reader.floats(width)?,
            bias: reader.floats(width)?,
        })
    }

    fn apply(&self, x: &[f32], out: &mut [f32]) {
        layer_norm(x, &self.scale, &self.bias, LAYER_NORM_EPSILON, out);
    }

    fn eval<const N: usize>(&self, x: &[f32]) -> [f32; N] {
        let mut out = [0.0; N];
        self.apply(x, &mut out);
        out
    }
}

/// `x + scale * relu(pointwise(depthwise(x)))`.
#[derive(Debug, Clone)]
struct ResBlock {
    scale: Box<[f32]>,
    /// `(9, channels)`: one row per kernel position.
    depthwise: Box<[f32]>,
    depthwise_bias: Box<[f32]>,
    pointwise: Dense,
}

/// Accumulate one freshly-computed row into an `avg_pool` output buffer,
/// scaling by `1 / (size * size)` when the last row of a pool band finishes.
fn avg_pool_row_accum(row: &[f32], y: usize, size: usize, channels: usize, out: &mut [f32]) {
    let pooled_y = y / size;
    let row_out_len = (row.len() / channels / size) * channels;
    let dst = &mut out[pooled_y * row_out_len..(pooled_y + 1) * row_out_len];
    if y.is_multiple_of(size) {
        dst.fill(0.0);
    }
    for (out_px, chunk) in dst
        .chunks_exact_mut(channels)
        .zip(row.chunks_exact(size * channels))
    {
        for px in chunk.chunks_exact(channels) {
            for (o, &v) in out_px.iter_mut().zip(px) {
                *o += v;
            }
        }
    }
    if y % size == size - 1 {
        let weight = 1.0 / (size * size) as f32;
        for o in dst {
            *o *= weight;
        }
    }
}

/// Emit any rows of a 3-row streaming ring that became ready after writing
/// input row `y`.
#[inline]
fn emit_ring_ready(
    in_ring: &[f32],
    row_len: usize,
    y: usize,
    side: usize,
    mut emit: impl FnMut(usize, &[f32], &[f32], &[f32]),
) {
    let r0 = &in_ring[0..row_len];
    let r1 = &in_ring[row_len..2 * row_len];
    let r2 = &in_ring[2 * row_len..3 * row_len];
    let idx = |ry: usize| match ry % 3 {
        0 => r0,
        1 => r1,
        _ => r2,
    };
    if y == 1 {
        emit(0, r1, r0, r1);
        if side == 2 {
            emit(1, r0, r1, r0);
        }
    } else if y >= 2 {
        let out_y = y - 1;
        emit(out_y, idx(out_y - 1), idx(out_y), idx(out_y + 1));
        if y + 1 == side {
            emit(y, idx(y - 1), idx(y), idx(y - 1));
        }
    }
}

impl ResBlock {
    fn read(reader: &mut Reader, channels: usize) -> Result<Self> {
        Ok(Self {
            scale: reader.floats(channels)?,
            depthwise: transpose(&reader.floats(channels * 9)?, channels, 9),
            depthwise_bias: reader.floats(channels)?,
            pointwise: Dense::read(reader, channels, channels)?,
        })
    }

    #[inline]
    fn weights(&self) -> simd::ResBlockWeights<'_> {
        simd::ResBlockWeights {
            depthwise: &self.depthwise,
            depthwise_bias: &self.depthwise_bias,
            pointwise: &self.pointwise.weight,
            pointwise_bias: &self.pointwise.bias,
            scale: &self.scale,
        }
    }

    #[inline]
    fn apply_row(
        &self,
        top: &[f32],
        mid: &[f32],
        bot: &[f32],
        side: usize,
        dw_row: &mut [f32],
        out_row: &mut [f32],
    ) {
        let channels = self.pointwise.inputs;
        simd::depthwise_reflect_3rows(
            top,
            mid,
            bot,
            side,
            &self.depthwise,
            &self.depthwise_bias,
            dw_row,
        );
        simd::conv_relu_residual(
            dw_row,
            &self.pointwise.weight,
            channels,
            &self.pointwise.bias,
            mid,
            &self.scale,
            out_row,
        );
    }

    /// Run `ResBlock` row-by-row in L1d, fusing `max_mean` and an optional
    /// `avg_pool` pass straight onto each freshly-written output row.
    fn apply_with_stats<const C: usize>(
        &self,
        input: &[f32],
        side: usize,
        row_scratch: &mut [f32],
        out: &mut [f32],
        pool: Option<(&mut [f32], usize)>,
    ) -> [[f32; C]; 2] {
        let row_len = side * C;
        let dw_row = &mut row_scratch[..row_len];
        let mut max = [f32::NEG_INFINITY; C];
        let mut sum = [0.0f32; C];
        simd::resblock_with_stats(self.weights(), input, side, dw_row, out, &mut max, &mut sum);
        if let Some((pooled, size)) = pool {
            avg_pool(out, side, size, C, pooled);
        }
        let inv = 1.0 / (side * side) as f32;
        [max, sum.map(|s| s * inv)]
    }
}

/// Mean over `size x size` cells.
fn avg_pool(input: &[f32], side: usize, size: usize, channels: usize, out: &mut [f32]) {
    let pooled = side / size;
    let weight = 1.0 / (size * size) as f32;
    for (index, out) in out.chunks_exact_mut(channels).enumerate() {
        let (top, left) = (index / pooled * size, index % pooled * size);
        out.fill(0.0);
        for y in top..top + size {
            for pixel in
                input[(y * side + left) * channels..][..size * channels].chunks_exact(channels)
            {
                for (out, value) in out.iter_mut().zip(pixel) {
                    *out += value;
                }
            }
        }
        for out in out {
            *out *= weight;
        }
    }
}

/// Per-channel maximum and mean over all pixels.
fn max_mean<const C: usize>(data: &[f32]) -> [[f32; C]; 2] {
    #[cfg(target_arch = "x86_64")]
    if matches!(C, 16 | 24 | 32 | 48) {
        let mut max = [0.0f32; C];
        let mut mean = [0.0f32; C];
        if simd::max_mean(data, &mut max, &mut mean) {
            return [max, mean];
        }
    }
    max_mean_scalar(data)
}

pub(super) fn max_mean_scalar<const C: usize>(data: &[f32]) -> [[f32; C]; 2] {
    let pixels = data.as_chunks::<C>().0;
    let mut max = [f32::NEG_INFINITY; C];
    let mut mean = [0.0; C];
    for pixel in pixels {
        for c in 0..C {
            max[c] = max[c].max(pixel[c]);
            mean[c] += pixel[c];
        }
    }
    [max, mean.map(|sum| sum / pixels.len() as f32)]
}

/// Per-channel population standard deviation.
fn deviation<const C: usize>(data: &[f32], mean: &[f32; C]) -> [f32; C] {
    #[cfg(target_arch = "x86_64")]
    if matches!(C, 16 | 24 | 32 | 48) {
        let mut out = [0.0f32; C];
        if simd::deviation(data, mean, &mut out) {
            return out;
        }
    }
    deviation_scalar(data, mean)
}

pub(super) fn deviation_scalar<const C: usize>(data: &[f32], mean: &[f32; C]) -> [f32; C] {
    let pixels = data.as_chunks::<C>().0;
    let mut sum = [0.0; C];
    for pixel in pixels {
        for c in 0..C {
            let centered = pixel[c] - mean[c];
            sum[c] += centered * centered;
        }
    }
    sum.map(|sum| (sum / pixels.len() as f32).sqrt())
}

/// Per-channel mean of the `K` largest values.
fn top_mean<const C: usize, const K: usize>(data: &[f32]) -> [f32; C] {
    let mut top = [[f32::NEG_INFINITY; C]; K];
    for pixel in data.as_chunks::<C>().0 {
        // Sink the pixel through the descending ranks, all channels at once.
        let mut value = *pixel;
        for rank in &mut top {
            for (held, value) in rank.iter_mut().zip(&mut value) {
                let (high, low) = if *value > *held {
                    (*value, *held)
                } else {
                    (*held, *value)
                };
                *held = high;
                *value = low;
            }
        }
    }
    std::array::from_fn(|c| top.iter().map(|rank| rank[c]).sum::<f32>() / K as f32)
}

fn silu_in_place(values: &mut [f32]) {
    for value in values {
        *value /= 1.0 + (-*value).exp();
    }
}

fn soft_clamp(value: f32, limit: f32) -> f32 {
    limit * value / (value.abs() + limit)
}

/// The layers that end both `avx8` and `struct_v2`.
#[derive(Debug, Clone)]
struct Projection {
    norm_in: LayerNorm,
    hidden: Dense,
    embed: Dense,
    norm_out: LayerNorm,
    logit: Dense,
}

impl Projection {
    fn read(reader: &mut Reader, inputs: usize) -> Result<Self> {
        Ok(Self {
            norm_in: LayerNorm::read(reader, inputs)?,
            hidden: Dense::read(reader, inputs, 128)?,
            embed: Dense::read(reader, 128, 32)?,
            norm_out: LayerNorm::read(reader, 32)?,
            logit: Dense::read(reader, 32, 1)?,
        })
    }

    fn eval(&self, features: &[f32], out: &mut [f32]) {
        let mut normalized_buf = [0.0f32; 252];
        let normalized = &mut normalized_buf[..features.len()];
        self.norm_in.apply(features, normalized);
        let mut hidden: [f32; 128] = self.hidden.eval(normalized);
        silu_in_place(&mut hidden);
        let embedding: [f32; 32] = self.norm_out.eval(&self.embed.eval::<32>(&hidden));
        let embedding = embedding.map(|value| soft_clamp(value, 5.0));
        let [logit] = self.logit.eval(&embedding);
        out[..32].copy_from_slice(&embedding);
        out[32] = soft_clamp(logit, 5.0);
    }
}

/// A row of three channel differences per block, with a block either side.
const D_ROW: usize = (TILE_BLOCKS + 2) * 3;

/// Buffers for one tile, reused over a page.
pub(super) struct Scratch {
    input: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    /// Single row buffer for streaming `ResBlock` depthwise output in L1d.
    row: Vec<f32>,
    /// Three 3-row rings for streaming `Turbo`'s `stem -> b0 -> b1 -> b2`
    /// pipeline (and `Avx8`'s `b0 -> b1`) through L2 without full-tile writes.
    rings: [Vec<f32>; 3],
    /// Channel differences of a tile's blocks inside a border of zeros.
    d: Vec<i32>,
    high_pass: Vec<i32>,
}

impl Scratch {
    pub(super) fn new() -> Self {
        Self {
            input: vec![0.0; TILE_CELLS * 29],
            a: vec![0.0; TILE_CELLS * 24],
            // Max needed: StructV2 stage 2 projected (32x32x24) = 24,576 floats.
            b: vec![0.0; 1024 * 24],
            c: vec![0.0; TILE_CELLS * 24],
            row: vec![0.0; TILE_BLOCKS * 48],
            rings: std::array::from_fn(|_| vec![0.0; 3 * TILE_BLOCKS * 24]),
            d: vec![0; (TILE_BLOCKS + 2) * D_ROW],
            high_pass: vec![0; TILE_CELLS * 3],
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct Avx8 {
    pub stem: Stem,
    blocks: [ResBlock; 2],
    projection: Projection,
}

impl Avx8 {
    pub(super) fn read(reader: &mut Reader) -> Result<Self> {
        Ok(Self {
            stem: Stem::read(reader)?,
            blocks: [ResBlock::read(reader, 16)?, ResBlock::read(reader, 16)?],
            projection: Projection::read(reader, 112)?,
        })
    }

    pub(super) fn eval(
        &self,
        tile: &Tile<'_>,
        moments: &Moments,
        scratch: &mut Scratch,
        out: &mut [f32],
    ) {
        const ROW_LEN: usize = TILE_BLOCKS * 16;
        let Scratch {
            a, b, row, rings, ..
        } = scratch;
        let input = tile.each_ref().map(|row| row.avx8);
        let mut abs_mean = [0.0f32; 8];
        for mean in tile.iter().flat_map(|row| row.avx8_mean) {
            for (sum, mean) in abs_mean.iter_mut().zip(mean) {
                *sum += mean;
            }
        }

        // Stream blocks[0] into a 3-row ring (12 KB), feed blocks[1]
        // immediately, and fuse max_mean + avg_pool(4x4) on every output row.
        let dw_row = &mut row[..ROW_LEN];
        let ring0 = &mut rings[0][..3 * ROW_LEN];
        let middle = &mut a[..256 * 16];
        let mut max0 = [f32::NEG_INFINITY; 16];
        let mut sum0 = [0.0f32; 16];
        let mut out_row = [0.0f32; ROW_LEN];
        let ran_fused = simd::avx8_pipeline(
            [self.blocks[0].weights(), self.blocks[1].weights()],
            &input,
            dw_row,
            ring0,
            &mut out_row,
            &mut max0,
            &mut sum0,
            middle,
        );
        if !ran_fused {
            for y in 0..TILE_BLOCKS {
                let top_y = if y == 0 { 1 } else { y - 1 };
                let bot_y = if y + 1 == TILE_BLOCKS {
                    TILE_BLOCKS - 2
                } else {
                    y + 1
                };
                let slot = (y % 3) * ROW_LEN;
                self.blocks[0].apply_row(
                    input[top_y],
                    input[y],
                    input[bot_y],
                    TILE_BLOCKS,
                    dw_row,
                    &mut ring0[slot..slot + ROW_LEN],
                );
                emit_ring_ready(ring0, ROW_LEN, y, TILE_BLOCKS, |out_y, t, m, bt| {
                    self.blocks[1].apply_row(t, m, bt, TILE_BLOCKS, dw_row, &mut out_row);
                    simd::max_sum_row(&out_row, &mut max0, &mut sum0);
                    avg_pool_row_accum(&out_row, out_y, 4, 16, middle);
                });
            }
        }
        let mean0 = sum0.map(|s| s * CELL_WEIGHT);
        avg_pool(middle, 16, 4, 16, &mut b[..16 * 16]);

        let [max1, mean1] = max_mean::<16>(middle);
        let [max2, mean2] = max_mean::<16>(&b[..16 * 16]);
        let mut features = [0.0f32; 112];
        features[0..16].copy_from_slice(&max0);
        features[16..32].copy_from_slice(&mean0);
        features[32..48].copy_from_slice(&max1);
        features[48..64].copy_from_slice(&mean1);
        features[64..80].copy_from_slice(&max2);
        features[80..96].copy_from_slice(&mean2);
        // The stem is linear, so its mean output is that of the mean colour.
        features[96..104].copy_from_slice(&self.stem.eval(moments.mean_rgb));
        for (i, sum) in abs_mean.into_iter().enumerate() {
            features[104 + i] = sum * CELL_WEIGHT;
        }
        self.projection.eval(&features, out);
    }
}

#[derive(Debug, Clone)]
pub(super) struct Turbo {
    /// Folded `22 -> 24` stem over `(mean_rgb, max_d, min_d, green_range)`.
    stem: Dense,
    /// Original weights of the centred `d - mean_d` inputs, folded into the
    /// per-tile bias once per tile.
    stem_mean_d: [[f32; 24]; 3],
    blocks: [ResBlock; 3],
    global: Dense,
    global_norm: LayerNorm,
    spatial_norm: LayerNorm,
    fuse: Dense,
    fuse_norm: LayerNorm,
    logit: Dense,
}

impl Turbo {
    pub(super) fn read(reader: &mut Reader) -> Result<Self> {
        let raw_w = reader.floats(24 * 22)?;
        let raw_b = reader.floats(24)?;
        let mut folded = vec![0.0f32; 10 * 24];
        let mut stem_mean_d = [[0.0f32; 24]; 3];
        for o in 0..24 {
            let w = |i: usize| f64::from(raw_w[o * 22 + i]);
            let wd = [w(3) + w(18), w(4) + w(19), w(5) + w(20)];
            folded[o] = (w(0) + wd[0] + wd[2]) as f32;
            folded[24 + o] = (w(1) - wd[0] + wd[1]) as f32;
            folded[2 * 24 + o] = (w(2) - wd[1] - wd[2]) as f32;
            for i in 0..3 {
                folded[(3 + i) * 24 + o] = (w(6 + i) + w(12 + i) + w(15 + i)) as f32;
                folded[(6 + i) * 24 + o] = (w(9 + i) + w(12 + i) - w(15 + i)) as f32;
                stem_mean_d[i][o] = raw_w[o * 22 + 18 + i];
            }
            folded[9 * 24 + o] = raw_w[o * 22 + 21];
        }
        Ok(Self {
            stem: Dense {
                inputs: 10,
                outputs: 24,
                weight: folded.into_boxed_slice(),
                bias: raw_b,
            },
            stem_mean_d,
            blocks: [
                ResBlock::read(reader, 24)?,
                ResBlock::read(reader, 24)?,
                ResBlock::read(reader, 24)?,
            ],
            global: Dense::read(reader, 12, 16)?,
            global_norm: LayerNorm::read(reader, 16)?,
            spatial_norm: LayerNorm::read(reader, 264)?,
            fuse: Dense::read(reader, 280, 64)?,
            fuse_norm: LayerNorm::read(reader, 64)?,
            logit: Dense::read(reader, 64, 1)?,
        })
    }

    pub(super) fn eval(
        &self,
        tile: &Tile<'_>,
        moments: &Moments,
        scratch: &mut Scratch,
        out: &mut [f32],
    ) {
        const FULL: usize = TILE_CELLS * 24;
        let Scratch {
            input,
            a,
            b,
            c,
            row,
            rings,
            ..
        } = scratch;

        let input = &mut input[..TILE_CELLS * 10];
        for (facts, input) in tile
            .iter()
            .flat_map(|row| row.facts)
            .zip(input.as_chunks_mut::<10>().0)
        {
            input[..9].copy_from_slice(&facts.scaled()[..9]);
            input[9] = f32::from(facts.green_range) * INV_255;
        }
        let mean_d = moments.mean_d;

        let mut tile_bias = [0.0f32; 24];
        for o in 0..24 {
            tile_bias[o] = self.stem.bias[o]
                - self.stem_mean_d[0][o] * mean_d[0]
                - self.stem_mean_d[1][o] * mean_d[1]
                - self.stem_mean_d[2][o] * mean_d[2];
        }

        // Stream stem -> b0 -> b1 -> b2 through three 3-row rings (54 KB total
        // in L2 instead of three 384 KB full-tile intermediates) in one
        // dispatched AVX2 frame (avoiding per-row XMM6-15 prologue overhead).
        const ROW_LEN: usize = TILE_BLOCKS * 24;
        let dw_row = &mut row[..ROW_LEN];
        let fine = &mut c[..FULL];
        let middle = &mut a[..256 * 24];
        let coarse = &mut b[..16 * 24];
        let mut max0 = [f32::NEG_INFINITY; 24];
        let mut sum0 = [0.0f32; 24];
        let ran_fused = simd::turbo_pipeline(
            &self.stem.weight,
            &tile_bias,
            [
                self.blocks[0].weights(),
                self.blocks[1].weights(),
                self.blocks[2].weights(),
            ],
            input,
            TILE_BLOCKS,
            dw_row,
            rings,
            fine,
            &mut max0,
            &mut sum0,
        );
        if !ran_fused {
            const IN_ROW: usize = TILE_BLOCKS * 10;
            let [r_stem, r_b0, r_b1] = rings;
            let (r_stem, r_b0, r_b1) = (
                &mut r_stem[..3 * ROW_LEN],
                &mut r_b0[..3 * ROW_LEN],
                &mut r_b1[..3 * ROW_LEN],
            );
            for y in 0..TILE_BLOCKS {
                let s_slot = (y % 3) * ROW_LEN;
                self.stem.conv_relu_with_bias(
                    &input[y * IN_ROW..(y + 1) * IN_ROW],
                    &tile_bias,
                    &mut r_stem[s_slot..s_slot + ROW_LEN],
                );
                emit_ring_ready(r_stem, ROW_LEN, y, TILE_BLOCKS, |y0, t0, m0, b0| {
                    let slot0 = (y0 % 3) * ROW_LEN;
                    self.blocks[0].apply_row(
                        t0,
                        m0,
                        b0,
                        TILE_BLOCKS,
                        dw_row,
                        &mut r_b0[slot0..slot0 + ROW_LEN],
                    );
                    emit_ring_ready(r_b0, ROW_LEN, y0, TILE_BLOCKS, |y1, t1, m1, b1| {
                        let slot1 = (y1 % 3) * ROW_LEN;
                        self.blocks[1].apply_row(
                            t1,
                            m1,
                            b1,
                            TILE_BLOCKS,
                            dw_row,
                            &mut r_b1[slot1..slot1 + ROW_LEN],
                        );
                        emit_ring_ready(r_b1, ROW_LEN, y1, TILE_BLOCKS, |y2, t2, m2, b2| {
                            let out_row = &mut fine[y2 * ROW_LEN..(y2 + 1) * ROW_LEN];
                            self.blocks[2].apply_row(t2, m2, b2, TILE_BLOCKS, dw_row, out_row);
                            simd::max_sum_row(out_row, &mut max0, &mut sum0);
                        });
                    });
                });
            }
        }
        let mean0 = sum0.map(|s| s * CELL_WEIGHT);
        avg_pool(fine, 64, 4, 24, middle);
        avg_pool(middle, 16, 4, 24, coarse);

        let [max1, mean1] = max_mean::<24>(middle);
        let [max2, mean2] = max_mean::<24>(coarse);
        let mut spatial = [0.0f32; 264];
        spatial[0..24].copy_from_slice(&max0);
        spatial[24..48].copy_from_slice(&mean0);
        spatial[48..72].copy_from_slice(&deviation(fine, &mean0));
        spatial[72..96].copy_from_slice(&max1);
        spatial[96..120].copy_from_slice(&top_mean::<24, 8>(middle));
        spatial[120..144].copy_from_slice(&mean1);
        spatial[144..168].copy_from_slice(&deviation(middle, &mean1));
        spatial[168..192].copy_from_slice(&max2);
        spatial[192..216].copy_from_slice(&top_mean::<24, 4>(coarse));
        spatial[216..240].copy_from_slice(&mean2);
        spatial[240..264].copy_from_slice(&deviation(coarse, &mean2));
        let mut global_in = [0.0f32; 12];
        global_in[0..3].copy_from_slice(&moments.mean_rgb);
        global_in[3..6].copy_from_slice(&moments.var_rgb.map(f32::sqrt));
        global_in[6..9].copy_from_slice(&mean_d);
        global_in[9..12].copy_from_slice(&moments.var_d.map(f32::sqrt));
        let mut global: [f32; 16] = self.global.eval(&global_in);
        relu_in_place(&mut global);

        let mut fused = [0.0; 280];
        self.spatial_norm.apply(&spatial, &mut fused[..264]);
        self.global_norm.apply(&global, &mut fused[264..]);
        let mut embedding: [f32; 64] = self.fuse.eval(&fused);
        silu_in_place(&mut embedding);
        let (out, logit) = out.split_at_mut(64);
        self.fuse_norm.apply(&embedding, out);
        self.logit.apply(out, logit);
    }
}

#[derive(Debug, Clone)]
struct Stage {
    project: Dense,
    residual: ResBlock,
}

impl Stage {
    fn read(reader: &mut Reader, inputs: usize, outputs: usize) -> Result<Self> {
        Ok(Self {
            project: Dense::read(reader, inputs, outputs)?,
            residual: ResBlock::read(reader, outputs)?,
        })
    }

    /// Runs one stage, fuses `max_mean` and optional 2x2 `avg_pool` onto
    /// `ResBlock`'s output rows, and returns `[max, mean]`.
    fn eval<const C: usize>(
        &self,
        input: &[f32],
        side: usize,
        projected: &mut [f32],
        scratch: &mut [f32],
        out: &mut [f32],
        pool_out: Option<&mut [f32]>,
    ) -> [[f32; C]; 2] {
        self.eval_with_bias(
            input,
            &self.project.bias,
            side,
            projected,
            scratch,
            out,
            pool_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_with_bias<const C: usize>(
        &self,
        input: &[f32],
        bias: &[f32],
        side: usize,
        projected: &mut [f32],
        row_scratch: &mut [f32],
        out: &mut [f32],
        pool_out: Option<&mut [f32]>,
    ) -> [[f32; C]; 2] {
        let length = side * side * C;
        self.project
            .conv_relu_with_bias(input, bias, &mut projected[..length]);
        let pool = pool_out.map(|p| (p, 2));
        self.residual.apply_with_stats(
            &projected[..length],
            side,
            row_scratch,
            &mut out[..length],
            pool,
        )
    }
}

#[derive(Debug, Clone)]
pub(super) struct StructV2 {
    pub stem: Stem,
    /// Original weights of the centred `d - mean_d` inputs in stage 1, folded
    /// into the per-tile bias once per tile.
    stage1_mean_d: [[f32; 16]; 3],
    stages: [Stage; 4],
    film_norm: LayerNorm,
    film_hidden: Dense,
    film: Dense,
    projection: Projection,
}

impl StructV2 {
    pub(super) fn read(reader: &mut Reader) -> Result<Self> {
        let stem = Stem::read(reader)?;
        let raw_w = reader.floats(16 * 49)?;
        let raw_b = reader.floats(16)?;
        let mut folded = vec![0.0f32; 29 * 16];
        let mut bias = vec![0.0f32; 16];
        let mut stage1_mean_d = [[0.0f32; 16]; 3];
        let [s_wr, s_wg, s_wb] = &stem.weight;
        for o in 0..16 {
            let w = |i: usize| f64::from(raw_w[o * 49 + i]);
            let wd = [
                w(0) + w(21) + w(30),
                w(1) + w(22) + w(31),
                w(2) + w(23) + w(32),
            ];
            let mut sr = 0.0f64;
            let mut sg = 0.0f64;
            let mut sb = 0.0f64;
            let mut sbias = 0.0f64;
            for k in 0..8 {
                let wk = w(41 + k);
                sr += wk * f64::from(s_wr[k]);
                sg += wk * f64::from(s_wg[k]);
                sb += wk * f64::from(s_wb[k]);
                sbias += wk * f64::from(stem.bias[k]);
            }
            folded[o] = (wd[0] + wd[2] + sr) as f32;
            folded[16 + o] = (-wd[0] + wd[1] + sg) as f32;
            folded[2 * 16 + o] = (-wd[1] - wd[2] + sb) as f32;
            for i in 0..3 {
                folded[(3 + i) * 16 + o] = (w(3 + i) + w(9 + i) + w(12 + i)) as f32;
                folded[(6 + i) * 16 + o] = (w(6 + i) + w(9 + i) - w(12 + i)) as f32;
                folded[(9 + i) * 16 + o] = raw_w[o * 49 + 15 + i];
                folded[(12 + i) * 16 + o] = (w(18 + i) - w(21 + i)) as f32;
                folded[(15 + i) * 16 + o] = raw_w[o * 49 + 24 + i];
                folded[(18 + i) * 16 + o] = raw_w[o * 49 + 27 + i];
                stage1_mean_d[i][o] = raw_w[o * 49 + 30 + i];
            }
            for k in 0..8 {
                folded[(21 + k) * 16 + o] = raw_w[o * 49 + 33 + k];
            }
            bias[o] = (f64::from(raw_b[o]) + sbias) as f32;
        }
        let stage1 = Stage {
            project: Dense {
                inputs: 29,
                outputs: 16,
                weight: folded.into_boxed_slice(),
                bias: bias.into_boxed_slice(),
            },
            residual: ResBlock::read(reader, 16)?,
        };
        Ok(Self {
            stem,
            stage1_mean_d,
            stages: [
                stage1,
                Stage::read(reader, 16, 24)?,
                Stage::read(reader, 24, 32)?,
                Stage::read(reader, 32, 48)?,
            ],
            film_norm: LayerNorm::read(reader, 108)?,
            film_hidden: Dense::read(reader, 108, 64)?,
            film: Dense::read(reader, 64, 96)?,
            projection: Projection::read(reader, 252)?,
        })
    }

    pub(super) fn eval(
        &self,
        tile: &Tile<'_>,
        moments: &Moments,
        scratch: &mut Scratch,
        out: &mut [f32],
    ) {
        let Scratch {
            input,
            a,
            b,
            c,
            row,
            d,
            high_pass,
            ..
        } = scratch;
        let input = &mut input[..TILE_CELLS * 29];
        let context = stem_input(tile, moments, input, d, high_pass);
        let mut tile_bias = [0.0f32; 16];
        for o in 0..16 {
            tile_bias[o] = self.stages[0].project.bias[o]
                - self.stage1_mean_d[0][o] * context[0]
                - self.stage1_mean_d[1][o] * context[1]
                - self.stage1_mean_d[2][o] * context[2];
        }

        let mut stage1: [[f32; 16]; 2] = self.stages[0].eval_with_bias(
            input,
            &tile_bias,
            64,
            a,
            row,
            c,
            Some(&mut b[..1024 * 16]),
        );
        // `stage1`'s `input` is dead once stage 1 finishes, so ping-pong the
        // pooled maps between `b` and `input` with no extra buffer.
        let stage2: [[f32; 24]; 2] =
            self.stages[1].eval(&b[..1024 * 16], 32, a, row, c, Some(&mut input[..256 * 24]));
        let mut stage3: [[f32; 32]; 2] =
            self.stages[2].eval(&input[..256 * 24], 16, a, row, c, Some(&mut b[..64 * 32]));
        let stage4: [[f32; 48]; 2] = self.stages[3].eval(&b[..64 * 32], 8, a, row, c, None);

        let mut film_in = [0.0f32; 108];
        film_in[0..96].copy_from_slice(stage4.as_flattened());
        film_in[96..108].copy_from_slice(&context);
        let normalized: [f32; 108] = self.film_norm.eval(&film_in);
        let mut hidden: [f32; 64] = self.film_hidden.eval(&normalized);
        silu_in_place(&mut hidden);
        let mut film: [f32; 96] = self.film.eval(&hidden);
        tanh_in_place(&mut film);

        // The graph modulates the whole feature maps.  The scale is at least
        // 0.5, so modulating their maximum and mean gives the same answer.
        let modulate = |stats: &mut [f32], scale: &[f32], shift: &[f32]| {
            for ((value, scale), shift) in stats.iter_mut().zip(scale).zip(shift) {
                *value = *value * (1.0 + 0.5 * scale) + 0.5 * shift;
            }
        };
        for stats in &mut stage1 {
            modulate(stats, &film[..16], &film[16..32]);
        }
        for stats in &mut stage3 {
            modulate(stats, &film[32..64], &film[64..]);
        }

        let mut features = [0.0f32; 252];
        features[0..32].copy_from_slice(stage1.as_flattened());
        features[32..80].copy_from_slice(stage2.as_flattened());
        features[80..144].copy_from_slice(stage3.as_flattened());
        features[144..240].copy_from_slice(stage4.as_flattened());
        features[240..252].copy_from_slice(&context);
        self.projection.eval(&features, out);
    }
}

/// Fill the folded 29 input channels of `struct_v2` and return its 12
/// page-context features.
fn stem_input(
    tile: &Tile<'_>,
    moments: &Moments,
    input: &mut [f32],
    d: &mut [i32],
    high_pass: &mut [i32],
) -> [f32; 12] {
    for (row, d) in tile.iter().zip(&mut d.as_chunks_mut::<D_ROW>().0[1..]) {
        for (facts, d) in row.facts.iter().zip(d[3..].as_chunks_mut::<3>().0) {
            let [red, green, blue] = facts.small[0].map(i32::from);
            *d = [red - green, green - blue, red - blue];
        }
    }

    // How far each block sits from the mean of its 3x3 neighbourhood, which
    // holds 4, 6 or 9 blocks.  In units of a 36th, that is exact.
    const HIGH_PASS_UNIT: f32 = INV_4080 / 36.0;
    let mut high_pass_sum = [0i32; 3];
    for (y, high_pass) in high_pass
        .as_chunks_mut::<{ TILE_BLOCKS * 3 }>()
        .0
        .iter_mut()
        .enumerate()
    {
        let row = |y: usize| -> &[i32; D_ROW] { d[y * D_ROW..][..D_ROW].try_into().unwrap() };
        let (above, here, below) = (row(y), row(y + 1), row(y + 2));
        let column: [i32; D_ROW] = std::array::from_fn(|i| above[i] + here[i] + below[i]);
        let rows = if y == 0 || y + 1 == TILE_BLOCKS { 2 } else { 3 };
        let distance = |i: usize, count: i32| {
            let sum = column[i] + column[i + 3] + column[i + 6];
            (count * here[i + 3] - sum).abs() * (36 / count)
        };
        let inside = rows * 3;
        for (i, out) in high_pass.iter_mut().enumerate() {
            *out = distance(i, inside);
        }
        for i in [
            0,
            1,
            2,
            TILE_BLOCKS * 3 - 3,
            TILE_BLOCKS * 3 - 2,
            TILE_BLOCKS * 3 - 1,
        ] {
            high_pass[i] = distance(i, rows * 2);
        }
        for block in high_pass.as_chunks::<3>().0 {
            for i in 0..3 {
                high_pass_sum[i] += block[i];
            }
        }
    }
    let mean_high_pass = high_pass_sum.map(|sum| sum as f32 * (HIGH_PASS_UNIT * CELL_WEIGHT));
    let clamp_scale = mean_high_pass.map(|mean| 1.0 / (mean + 0.008));

    let mut d_row = [[0.0f32; 3]; TILE_BLOCKS];
    let mut clamped = [[0.0f32; 3]; TILE_BLOCKS];
    for (y, input) in input
        .as_chunks_mut::<{ TILE_BLOCKS * 29 }>()
        .0
        .iter_mut()
        .enumerate()
    {
        let d = &d[(y + 1) * D_ROW + 3..][..TILE_BLOCKS * 3];
        for (out, &d) in d_row.as_flattened_mut().iter_mut().zip(d) {
            *out = d as f32 * INV_4080;
        }
        simd::soft_clamp_row(&d_row, clamp_scale, 15.0, &mut clamped);
        let high_pass = high_pass[y * TILE_BLOCKS * 3..].as_chunks::<3>().0;
        for (x, input) in input.as_chunks_mut::<29>().0.iter_mut().enumerate() {
            let scaled = tile[y].facts[x].scaled();
            // The graph's own BT.601 weights, unlike goresan's BT.709 luma.
            let luma = 0.299 * scaled[0] + 0.587 * scaled[1] + 0.114 * scaled[2];
            input[..12].copy_from_slice(&scaled);
            input[12..15].copy_from_slice(&d_row[x].map(|d| d * luma));
            input[15..18].copy_from_slice(&high_pass[x].map(|v| v as f32 * HIGH_PASS_UNIT));
            input[18..21].copy_from_slice(&clamped[x]);
            input[21..29].copy_from_slice(&tile[y].struct_max[x]);
        }
    }

    let mut context = [0.0; 12];
    context[..3].copy_from_slice(&moments.mean_d);
    context[3..6].copy_from_slice(&moments.var_d.map(|variance| (variance + 1e-8).sqrt()));
    context[6..9].copy_from_slice(&mean_high_pass);
    context[9..].copy_from_slice(&moments.range_d);
    context
}

#[derive(Debug, Clone)]
struct Fold {
    mean: Box<[f32]>,
    scale: Box<[f32]>,
    /// Weights of the soft maximum, the maximum and the mean, in that order.
    weight: Box<[f32]>,
    bias: f32,
}

/// Five linear page classifiers over how far tiles stand out from their page.
#[derive(Debug, Clone)]
pub(super) struct Head {
    folds: Vec<Fold>,
    gain: Box<[f32]>,
    offset: Box<[f32]>,
}

impl Head {
    pub(super) fn read(reader: &mut Reader) -> Result<Self> {
        let folds = (0..FOLDS)
            .map(|_| {
                Ok(Fold {
                    mean: reader.floats(VECTOR)?,
                    scale: reader.floats(VECTOR)?,
                    weight: reader.floats(VECTOR * 3)?,
                    bias: reader.floats(1)?[0],
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            folds,
            gain: reader.floats(FOLDS)?,
            offset: reader.floats(FOLDS)?,
        })
    }

    pub(super) fn eval(&self, tiles: &[[f32; VECTOR]]) -> [f32; FOLDS] {
        let tile_weight = 1.0 / tiles.len() as f32;
        std::array::from_fn(|index| {
            let fold = &self.folds[index];
            let mut soft_max = [0.0f32; VECTOR];
            let mut max = [0.0f32; VECTOR];
            let mut mean = [0.0f32; VECTOR];
            for i in 0..VECTOR {
                let values = tiles
                    .iter()
                    .map(|tile| (tile[i] - fold.mean[i]) * fold.scale[i]);
                mean[i] = values.clone().sum::<f32>() * tile_weight;
                let deltas = values.map(|value| value - mean[i]);
                max[i] = deltas.clone().fold(f32::NEG_INFINITY, f32::max);
                let exponentials: f32 = deltas.map(|delta| (2.0 * (delta - max[i])).exp()).sum();
                soft_max[i] = max[i] + (exponentials * tile_weight).max(1e-12).ln() / 2.0;
            }
            let raw = fold.bias
                + dot(&soft_max, &fold.weight[..VECTOR])
                + dot(&max, &fold.weight[VECTOR..2 * VECTOR])
                + dot(&mean, &fold.weight[2 * VECTOR..]);
            ((self.gain[index] * raw + self.offset[index]) / 3.0).tanh()
        })
    }
}
