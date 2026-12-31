//! The three OGSOX v2 backbones and the page head, over `H x W x C` tensors.
//!
//! Names follow the exported graphs: `avx8`, `turbo` and `struct_v2`.  Each
//! turns one tile into an embedding and a logit; the head pools those over the
//! page.

use std::ops::Range;

use crate::error::Result;
use crate::math::{dense_transposed, layer_norm, relu_in_place, tanh_in_place};
use crate::ogsox::LAYER_NORM_EPSILON;
use crate::weights::{Reader, transpose};

use super::simd;

/// Precision mode for the residual pointwise 1x1 convolutions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// Quantized per-row INT8 where the CPU has a dot-product instruction.
    Fast,
    /// Exact float32 kernels.
    Fp32,
}

/// Tiles are 64x64 blocks of 4x4 pixels.
pub(super) const TILE_BLOCKS: usize = 64;
pub(super) const TILE_CELLS: usize = TILE_BLOCKS * TILE_BLOCKS;
/// `struct_v2`, `turbo` and `avx8` embeddings, each followed by its logit.
pub const VECTOR: usize = 33 + 65 + 33;
/// How many calibrated folds vote on a page.
pub const FOLDS: usize = 5;

const CELL_WEIGHT: f32 = 1.0 / TILE_CELLS as f32;
const ROW_WEIGHT: f32 = 1.0 / TILE_BLOCKS as f32;
pub(super) const INV_255: f32 = 1.0 / 255.0;
pub(super) const INV_4080: f32 = 1.0 / (16.0 * 255.0);

/// The reductions of one 4x4 pixel block that the backbones share.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(super) struct StemBlock {
    /// The input channels of `avx8`: its largest absolute stem outputs, then
    /// the output for the mean colour.
    pub avx8: [f32; 16],
    /// The mean of its absolute stem outputs.
    pub avx8_mean: [f32; 8],
    pub struct_max: [f32; 8],
    pub facts: Facts,
}

impl StemBlock {
    pub(super) fn new(
        avx8_stem: &Stem,
        avx8_max: [f32; 8],
        avx8_mean: [f32; 8],
        struct_max: [f32; 8],
        facts: Facts,
    ) -> Self {
        let mean_rgb = facts.small[0].map(|sum| f32::from(sum) * INV_4080);
        let mut avx8 = [0.0; 16];
        avx8[..8].copy_from_slice(&avx8_max);
        avx8[8..].copy_from_slice(&avx8_stem.eval(mean_rgb));
        Self {
            avx8,
            avx8_mean,
            struct_max,
            facts,
        }
    }

    /// A block of sixteen pixels of the same `color`, which needs each stem
    /// once, not sixteen times.
    pub(super) fn solid(avx8_stem: &Stem, struct_stem: &Stem, color: [u8; 3]) -> Self {
        let unit = color.map(|value| f32::from(value) * INV_255);
        let avx8 = avx8_stem.eval(unit).map(f32::abs);
        let struct_max = struct_stem.eval(unit).map(f32::abs);
        Self::new(avx8_stem, avx8, avx8, struct_max, Facts::solid(color))
    }
}

/// What a block's colours are, as exact small integers that become `f32` when
/// read.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(super) struct Facts {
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

impl Facts {
    pub(super) fn solid(color: [u8; 3]) -> Self {
        let [r, g, b] = color.map(i16::from);
        let d = [r - g, g - b, r - b];
        Self {
            small: [[r * 16, g * 16, b * 16], d, d, d.map(|v| (v * 2).abs())],
            solid: Some(color),
            green_range: 0,
        }
    }

    /// `small` as `(mean_rgb, max_d, min_d, quarter_mid)` over unit pixels.
    #[inline]
    pub(super) fn scaled(&self) -> [f32; 12] {
        let small = self.small.as_flattened();
        std::array::from_fn(|i| f32::from(small[i]) * if i < 3 { INV_4080 } else { INV_255 })
    }
}

/// Rows of 64 reduced blocks, split by reader so each backbone streams only
/// the bytes it needs.
#[derive(Default)]
pub(super) struct Blocks {
    facts: Vec<Facts>,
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

    /// Integer facts only, for a row that skips the float stem projections.
    pub(super) fn facts_row_mut(&mut self, range: Range<usize>) -> &mut [Facts] {
        &mut self.facts[range]
    }

    /// Blocks to fill in with [`BlockRowMut::set`].
    pub(super) fn row_mut(&mut self, range: Range<usize>) -> BlockRowMut<'_> {
        BlockRowMut {
            facts: &mut self.facts[range.clone()],
            avx8: &mut self.avx8[range.clone()],
            avx8_mean: &mut self.avx8_mean[range.clone()],
            struct_max: &mut self.struct_max[range],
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

    /// The 64 blocks starting at `at`.
    pub(super) fn row(&self, at: usize) -> BlockRow<'_> {
        let range = at..at + TILE_BLOCKS;
        BlockRow {
            facts: &self.facts[range.clone()],
            avx8: self.avx8[range.clone()].as_flattened(),
            avx8_mean: &self.avx8_mean[range.clone()],
            struct_max: &self.struct_max[range],
        }
    }

    #[cfg(test)]
    pub(super) fn block(&self, at: usize) -> StemBlock {
        StemBlock {
            avx8: self.avx8[at],
            avx8_mean: self.avx8_mean[at],
            struct_max: self.struct_max[at],
            facts: self.facts[at],
        }
    }
}

/// Neighbouring blocks being reduced.
pub(super) struct BlockRowMut<'a> {
    facts: &'a mut [Facts],
    avx8: &'a mut [[f32; 16]],
    avx8_mean: &'a mut [[f32; 8]],
    struct_max: &'a mut [[f32; 8]],
}

impl BlockRowMut<'_> {
    pub(super) fn len(&self) -> usize {
        self.facts.len()
    }

    #[inline(always)]
    pub(super) fn set(&mut self, index: usize, block: &StemBlock) {
        self.facts[index] = block.facts;
        self.avx8[index] = block.avx8;
        self.avx8_mean[index] = block.avx8_mean;
        self.struct_max[index] = block.struct_max;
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

impl BlockRow<'_> {
    /// Whether the networks cannot tell block `x` from the one to its left.
    fn repeats_left(&self, x: usize) -> bool {
        let (left, here) = (&self.facts[x - 1], &self.facts[x]);
        // A colour decides everything else about a solid block.
        here == left
            && (here.solid.is_some()
                || self.avx8[(x - 1) * 16..x * 16] == self.avx8[x * 16..(x + 1) * 16]
                    && self.struct_max[x - 1] == self.struct_max[x])
    }
}

/// 64 borrowed rows of 64 blocks each.
pub(super) type Tile<'a> = [BlockRow<'a>; TILE_BLOCKS];

/// Statistics over a tile's blocks, from exact integer sums.
#[derive(Clone, Copy)]
pub(super) struct Moments {
    mean_rgb: [f32; 3],
    var_rgb: [f32; 3],
    mean_d: [f32; 3],
    var_d: [f32; 3],
    /// Mean of `max_d - min_d`.
    range_d: [f32; 3],
    /// The largest difference between two channels of a pixel.
    pub(super) chroma: u16,
    /// Per row, a bit for each block the same as the one to its left.  The
    /// networks need not compute such a column again.  [`Self::new`] compares
    /// facts, which is all `turbo` reads.
    repeats: [u64; TILE_BLOCKS],
}

impl Moments {
    pub(super) fn new(tile: &Tile<'_>) -> Self {
        let mut sums = [0i64; 6];
        let mut squares = [0i64; 6];
        let mut ranges = [0i32; 3];
        let mut chroma = 0;
        let mut repeats = [0u64; TILE_BLOCKS];
        for (row, repeats) in tile.iter().zip(&mut repeats) {
            let row = simd::moments_row(row.facts);
            *repeats = row.repeats;
            chroma = chroma.max(row.chroma.unsigned_abs());
            for i in 0..6 {
                sums[i] += i64::from(row.sums[i]);
                squares[i] += i64::from(row.squares[i]);
            }
            for i in 0..3 {
                ranges[i] += i32::from(row.ranges[i]);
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
            repeats,
            chroma,
            range_d: ranges.map(|sum| sum as f32 * (INV_255 * CELL_WEIGHT)),
        }
    }

    /// Drop the repeats that `avx8` or `struct_v2` can tell apart.  Their
    /// inputs must be filled in, which the integer-only pass does not do.
    pub(super) fn for_every_backbone(mut self, tile: &Tile<'_>) -> Self {
        for (repeats, row) in self.repeats.iter_mut().zip(tile) {
            let mut left = *repeats;
            while left != 0 {
                let x = left.trailing_zeros() as usize;
                if !row.repeats_left(x) {
                    *repeats &= !(1 << x);
                }
                left &= left - 1;
            }
        }
        self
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
    quant_i16: Option<simd::QuantI16>,
}

impl Dense {
    fn read(reader: &mut Reader, inputs: usize, outputs: usize) -> Result<Self> {
        Ok(Self {
            inputs,
            outputs,
            weight: transpose(&reader.floats(outputs * inputs)?, outputs, inputs),
            bias: reader.floats(outputs)?,
            quant_i16: None,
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

    /// Apply to every pixel of a row with an explicit bias, then ReLU.
    fn conv_relu_with_bias<const C: usize>(
        &self,
        input: &[f32],
        bias: &[f32],
        repeats: u64,
        out: &mut [f32],
    ) {
        simd::conv_relu(input, &self.weight, C, self.inputs, bias, repeats, out);
        fill_repeats::<C>(out, repeats);
    }

    /// Apply to every pixel of a row, using INT16 weights in fast mode.
    fn conv_relu_with_bias_mode<const C: usize>(
        &self,
        input: &[f32],
        bias: &[f32],
        repeats: u64,
        mode: Mode,
        out: &mut [f32],
    ) {
        if mode == Mode::Fast
            && let Some(quant) = &self.quant_i16
            && simd::conv_relu_i16(input, bias, repeats, quant, out)
        {
            fill_repeats::<C>(out, repeats);
            return;
        }
        self.conv_relu_with_bias::<C>(input, bias, repeats, out);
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
    pointwise_bias_folded: Box<[f32]>,
    /// `None` keeps the block in float32 in fast mode too.
    pointwise_i8: Option<simd::QuantI8>,
}

/// Sum the row on its own first: thousands of values added to one running
/// `f32` drift.
fn add_row<const C: usize>(row: &[f32], max: &mut [f32; C], sum: &mut [f32; C]) {
    let mut row_sum = [0.0; C];
    simd::max_sum_row(row, max, &mut row_sum);
    for (sum, row) in sum.iter_mut().zip(row_sum) {
        *sum += row;
    }
}

/// Add every `size` pixels of `row` to one pixel of `out`.
fn pool_row(row: &[f32], size: usize, channels: usize, out: &mut [f32]) {
    if simd::pool_row(row, size, channels, out) {
        return;
    }
    for (out_px, chunk) in out
        .chunks_exact_mut(channels)
        .zip(row.chunks_exact(size * channels))
    {
        for px in chunk.chunks_exact(channels) {
            for (o, &v) in out_px.iter_mut().zip(px) {
                *o += v;
            }
        }
    }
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
    pool_row(row, size, channels, dst);
    if y % size == size - 1 {
        let weight = 1.0 / (size * size) as f32;
        simd::scale_row(dst, weight);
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

/// The columns a set of [`Moments::repeats`] leaves to compute.
pub(super) fn fresh(repeats: u64, side: usize) -> impl Iterator<Item = usize> {
    (0..side).filter(move |x| repeats >> x & 1 == 0)
}

/// The columns that still equal the one to their left after a 3x3 convolution
/// whose rows all repeat `repeats`.  Reflected edges only read known columns.
fn blur_repeats(repeats: u64, side: usize) -> u64 {
    let same = repeats | 1;
    same & (same << 1 | 1) & (same >> 1 | 1 << (side - 1)) & !1
}

/// Copy into each column in `repeats` the one to its left.
fn fill_repeats<const C: usize>(row: &mut [f32], repeats: u64) {
    let row = row.as_chunks_mut::<C>().0;
    let mut left = repeats;
    while left != 0 {
        let x = left.trailing_zeros() as usize;
        row[x] = row[x - 1];
        left &= left - 1;
    }
}

/// Copy into each column in `repeats` the one to its left, for a row of
/// `channels`-wide pixels.
fn fill_repeated_columns(row: &mut [f32], channels: usize, repeats: u64) {
    let mut left = repeats;
    while left != 0 {
        let x = left.trailing_zeros() as usize;
        let (head, tail) = row.split_at_mut(x * channels);
        tail[..channels].copy_from_slice(&head[(x - 1) * channels..x * channels]);
        left &= left - 1;
    }
}

/// Copy repeated columns for a row of `channels`-wide `i16` pixels.
fn fill_repeated_columns_i16(row: &mut [i16], channels: usize, repeats: u64) {
    let mut left = repeats;
    while left != 0 {
        let x = left.trailing_zeros() as usize;
        let (head, tail) = row.split_at_mut(x * channels);
        tail[..channels].copy_from_slice(&head[(x - 1) * channels..x * channels]);
        left &= left - 1;
    }
}

#[inline]
fn round_to_i16(value: f32) -> i16 {
    // `f32::round` is a library call on baseline x86-64.
    (value + 0.5f32.copysign(value)).clamp(-32_767.0, 32_767.0) as i16
}

impl ResBlock {
    fn read(reader: &mut Reader, channels: usize) -> Result<Self> {
        let scale = reader.floats(channels)?;
        let depthwise = transpose(&reader.floats(channels * 9)?, channels, 9);
        let depthwise_bias = reader.floats(channels)?;
        let pointwise = Dense::read(reader, channels, channels)?;
        let pointwise_i8 = simd::QuantI8::from_weight_io(&pointwise.weight, channels, channels);
        let mut folded = pointwise.bias.to_vec();
        for (co, slot) in folded.iter_mut().enumerate() {
            let mut sum = f64::from(pointwise.bias[co]);
            for (ci, &bias) in depthwise_bias.iter().enumerate() {
                sum += f64::from(bias) * f64::from(pointwise.weight[ci * channels + co]);
            }
            *slot = sum as f32;
        }
        Ok(Self {
            scale,
            depthwise,
            depthwise_bias,
            pointwise,
            pointwise_bias_folded: folded.into_boxed_slice(),
            pointwise_i8: Some(pointwise_i8),
        })
    }

    /// Columns in `repeats` get the output of the one to their left.
    #[inline]
    fn apply_row<const C: usize>(
        &self,
        rows: [&[f32]; 3],
        repeats: u64,
        mode: Mode,
        dw_row: &mut [f32],
        out_row: &mut [f32],
    ) {
        if mode == Mode::Fast
            && let Some(quant) = &self.pointwise_i8
        {
            let bounds = simd::depthwise_reflect_3rows_no_bias_range(
                rows,
                dw_row.len() / C,
                &self.depthwise,
                repeats,
                dw_row,
            );
            // Only a scan for the range would read the repeated columns.
            if bounds.is_none() {
                fill_repeats::<C>(dw_row, repeats);
            }
            if simd::conv_relu_residual_i8_with_bounds(
                dw_row,
                &self.pointwise_bias_folded,
                rows[1],
                &self.scale,
                repeats,
                quant,
                bounds,
                out_row,
            ) {
                fill_repeats::<C>(out_row, repeats);
                return;
            }
            simd::depthwise_reflect_3rows(
                rows,
                dw_row.len() / C,
                &self.depthwise,
                &self.depthwise_bias,
                repeats,
                dw_row,
            );
        } else {
            simd::depthwise_reflect_3rows(
                rows,
                dw_row.len() / C,
                &self.depthwise,
                &self.depthwise_bias,
                repeats,
                dw_row,
            );
        }
        simd::conv_relu_residual(
            dw_row,
            &self.pointwise.weight,
            &self.pointwise.bias,
            rows[1],
            &self.scale,
            repeats,
            out_row,
        );
        fill_repeats::<C>(out_row, repeats);
    }
}

/// Run residual blocks over a `side x side` map one row at a time.
///
/// `fill` writes a row of the input, and returns which columns repeat the one to
/// their left, and `emit` receives each row of the output.
/// `rings` holds three rows of every block's input and one of the output, which
/// is all that ever exists of the maps in between.  Output rows in `known` are
/// not emitted, nor is anything computed that only they need.
#[allow(clippy::too_many_arguments)]
fn stream_blocks<const C: usize>(
    blocks: &[ResBlock],
    side: usize,
    rings: &mut [AlignedFloats],
    dw_row: &mut [f32],
    mode: Mode,
    known: Range<usize>,
    mut fill: impl FnMut(usize, &mut [f32]) -> u64,
    emit: &mut dyn FnMut(usize, &[f32]),
) {
    let row_len = side * C;
    let mut repeats = [[0; 3]; 4];
    for y in 0..side {
        if !needless(&known, y, blocks.len()) {
            repeats[0][y % 3] = fill(y, &mut rings[0][y % 3 * row_len..][..row_len]);
        }
        advance::<C>(
            blocks,
            rings,
            &mut repeats,
            &mut dw_row[..row_len],
            mode,
            &known,
            y,
            emit,
        );
    }
}

/// Whether row `y` is only read, through `later` more blocks, by known rows.
fn needless(known: &Range<usize>, y: usize, later: usize) -> bool {
    y >= known.start + later && y + later < known.end
}

/// Run every row that became ready once row `y` of `rings[0]` was written.
#[allow(clippy::too_many_arguments)]
fn advance<const C: usize>(
    blocks: &[ResBlock],
    rings: &mut [AlignedFloats],
    repeats: &mut [[u64; 3]],
    dw_row: &mut [f32],
    mode: Mode,
    known: &Range<usize>,
    y: usize,
    emit: &mut dyn FnMut(usize, &[f32]),
) {
    let (row_len, side) = (dw_row.len(), dw_row.len() / C);
    let ([block, later @ ..], [ring, rings @ ..]) = (blocks, rings) else {
        return;
    };
    let [same, repeats @ ..] = repeats else {
        return;
    };
    emit_ring_ready(ring, row_len, y, side, |y, top, mid, bot| {
        let slot = if later.is_empty() { 0 } else { y % 3 * row_len };
        let out = &mut rings[0][slot..slot + row_len];
        let needless = needless(known, y, later.len());
        if !needless {
            let around = y.saturating_sub(1)..=(y + 1).min(side - 1);
            let same = blur_repeats(around.fold(!0, |all, y| all & same[y % 3]), side);
            block.apply_row::<C>([top, mid, bot], same, mode, dw_row, out);
            repeats[0][y % 3] = same;
        }
        if !later.is_empty() {
            advance::<C>(later, rings, repeats, dw_row, mode, known, y, emit);
        } else if !needless {
            emit(y, out);
        }
    });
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
    let mut out = [0.0f32; C];
    if simd::top_mean(data, C, K, &mut out) {
        return out;
    }
    top_mean_scalar::<C, K>(data)
}

pub(super) fn top_mean_scalar<const C: usize, const K: usize>(data: &[f32]) -> [f32; C] {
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

pub(super) fn soft_clamp(value: f32, limit: f32) -> f32 {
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
        simd::silu_in_place(&mut hidden);
        let embedding: [f32; 32] = self.norm_out.eval(&self.embed.eval::<32>(&hidden));
        let embedding = embedding.map(|value| soft_clamp(value, 5.0));
        let [logit] = self.logit.eval(&embedding);
        out[..32].copy_from_slice(&embedding);
        out[32] = soft_clamp(logit, 5.0);
    }
}

/// A row of three channel differences per block, with a block either side.
const D_ROW: usize = (TILE_BLOCKS + 2) * 3;

/// Floats that start where an AVX2 vector may, so that no load of one crosses
/// two cache lines.
struct AlignedFloats {
    /// Never grows, as that could move it.
    data: Vec<f32>,
    start: usize,
}

impl AlignedFloats {
    fn zeros(len: usize) -> Self {
        // Aligned buffers were slower on Apple's cores.
        let align = if cfg!(target_arch = "x86_64") { 32 } else { 4 };
        let mut data = vec![0.0; len + align / 4 - 1];
        // Any offset is correct, only slower, should it not find one.
        let start = data.as_ptr().align_offset(align).min(data.len() - len);
        data.truncate(start + len);
        Self { data, start }
    }
}

impl std::ops::Deref for AlignedFloats {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        &self.data[self.start..]
    }
}

impl std::ops::DerefMut for AlignedFloats {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.data[self.start..]
    }
}

/// Buffers for one tile, reused over a page.
pub(super) struct Scratch {
    /// Pooled maps, the only ones that are ever whole.
    maps: [AlignedFloats; 2],
    /// See [`stream_blocks`]; `turbo` chains the most blocks, three.
    rings: [AlignedFloats; 4],
    dw_row: AlignedFloats,
    /// Channel differences of a tile's blocks inside a border of zeros.
    d: Vec<i32>,
    high_pass: Vec<i32>,
}

impl Scratch {
    pub(super) fn new() -> Self {
        // No row is longer than `turbo`'s, 64 blocks of 24 channels.
        const LONGEST_ROW: usize = TILE_BLOCKS * 24;
        Self {
            maps: [1024 * 16, 256 * 24].map(AlignedFloats::zeros),
            rings: std::array::from_fn(|_| AlignedFloats::zeros(3 * LONGEST_ROW)),
            dw_row: AlignedFloats::zeros(LONGEST_ROW),
            d: vec![0; (TILE_BLOCKS + 2) * D_ROW],
            high_pass: vec![0; TILE_CELLS * 3],
        }
    }
}

/// Statistics of `avx8`'s final map over the rows a tile shares with the one
/// below it.  Two 3x3 convolutions blur two rows at each edge of a tile, so of
/// the twelve shared rows of blocks, eight come out the same in both.
#[derive(Clone)]
pub(super) struct SharedRows {
    max: [f32; 16],
    sum: [f32; 16],
    /// Sums over the 4x4 cells of the lower tile's first three rows of cells.
    cells: [f32; 3 * 16 * 16],
}

impl SharedRows {
    /// Where the rows are in the lower tile.
    const LOWER: Range<usize> = 2..10;
    /// How much further down they are in the upper tile.
    const SHIFT: usize = super::STRIDE / 4;

    fn new() -> Self {
        Self {
            max: [f32::NEG_INFINITY; 16],
            sum: [0.0; 16],
            cells: [0.0; 3 * 16 * 16],
        }
    }

    /// Add row `y` of the lower tile.
    fn add(&mut self, y: usize, row: &[f32]) {
        add_row(row, &mut self.max, &mut self.sum);
        pool_row(row, 4, 16, &mut self.cells[y / 4 * 16 * 16..][..16 * 16]);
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

    /// `shared` holds the rows known from the tile above, if any, and is left
    /// with those of this tile.
    pub(super) fn eval(
        &self,
        tile: &Tile<'_>,
        moments: &Moments,
        mode: Mode,
        shared: &mut Option<SharedRows>,
        scratch: &mut Scratch,
        out: &mut [f32],
    ) {
        let Scratch {
            maps: [middle, coarse],
            rings,
            dw_row,
            ..
        } = scratch;
        let (middle, coarse) = (&mut middle[..256 * 16], &mut coarse[..16 * 16]);
        let mut abs_mean = [0.0f32; 8];
        for row in tile {
            let mut row_sum = [0.0f32; 8];
            for mean in row.avx8_mean {
                for (sum, mean) in row_sum.iter_mut().zip(mean) {
                    *sum += mean;
                }
            }
            for (sum, row) in abs_mean.iter_mut().zip(row_sum) {
                *sum += row;
            }
        }

        middle.fill(0.0);
        let mut max0 = [f32::NEG_INFINITY; 16];
        let mut sum0 = [0.0f32; 16];
        // The shared rows are always summed on their own, so reusing them does
        // not change the rounding.
        let above = shared.take();
        let known = above.as_ref().map_or(0..0, |_| SharedRows::LOWER);
        let mut upper = above.unwrap_or_else(SharedRows::new);
        let below = shared.insert(SharedRows::new());
        stream_blocks::<16>(
            &self.blocks,
            TILE_BLOCKS,
            rings,
            dw_row,
            mode,
            known,
            |y, row| {
                row.copy_from_slice(tile[y].avx8);
                moments.repeats[y]
            },
            &mut |y, row| {
                if SharedRows::LOWER.contains(&y) {
                    upper.add(y, row);
                    return;
                }
                add_row(row, &mut max0, &mut sum0);
                pool_row(row, 4, 16, &mut middle[y / 4 * 16 * 16..][..16 * 16]);
                if let Some(y) = y.checked_sub(SharedRows::SHIFT)
                    && SharedRows::LOWER.contains(&y)
                {
                    below.add(y, row);
                }
            },
        );
        for (sum, shared) in middle.iter_mut().zip(&upper.cells) {
            *sum += shared;
        }
        for sum in &mut *middle {
            *sum *= 1.0 / 16.0;
        }
        for i in 0..16 {
            max0[i] = max0[i].max(upper.max[i]);
            sum0[i] += upper.sum[i];
        }
        let mean0 = sum0.map(|s| s * CELL_WEIGHT);
        avg_pool(middle, 16, 4, 16, coarse);

        let [max1, mean1] = max_mean::<16>(middle);
        let [max2, mean2] = max_mean::<16>(coarse);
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
    /// Pre-scaled weights matching the fixed-point integer stem inputs.
    stem_fixed_i16: simd::QuantI16,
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
        let folded = folded.into_boxed_slice();
        let scaled: Vec<f32> = folded.iter().map(|v| v / 8160.0).collect();
        let stem = Dense {
            inputs: 10,
            outputs: 24,
            weight: folded,
            bias: raw_b,
            quant_i16: None,
        };
        let stem_fixed_i16 = simd::QuantI16::from_weight_io(&scaled, 10, 24);
        let mut blocks = [
            ResBlock::read(reader, 24)?,
            ResBlock::read(reader, 24)?,
            ResBlock::read(reader, 24)?,
        ];
        // Of all layers, quantizing this one moves the scores the most: without
        // it the largest error nearly halves, for 2% more time.  Not measured on
        // aarch64, whose INT8 kernels differ.
        if cfg!(target_arch = "x86_64") {
            blocks[2].pointwise_i8 = None;
        }
        Ok(Self {
            stem,
            stem_fixed_i16,
            stem_mean_d,
            blocks,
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
        mode: Mode,
        scratch: &mut Scratch,
        out: &mut [f32],
    ) {
        let Scratch {
            maps: [middle, coarse],
            rings,
            dw_row,
            ..
        } = scratch;
        let (middle, coarse) = (&mut middle[..256 * 24], &mut coarse[..16 * 24]);
        let mean_d = moments.mean_d;

        let mut tile_bias = [0.0f32; 24];
        for o in 0..24 {
            tile_bias[o] = self.stem.bias[o]
                - self.stem_mean_d[0][o] * mean_d[0]
                - self.stem_mean_d[1][o] * mean_d[1]
                - self.stem_mean_d[2][o] * mean_d[2];
        }

        let mut in_row = [0.0f32; TILE_BLOCKS * 10];
        let mut in_row_i16 = [0i16; TILE_BLOCKS * 10];
        let fixed = (mode == Mode::Fast).then_some(&self.stem_fixed_i16);
        let mut max0 = [f32::NEG_INFINITY; 24];
        // The deviation needs the mean first, so take both per row and combine
        // the rows, instead of keeping the whole map for a second pass.
        let mut row_means = [[0.0f32; 24]; TILE_BLOCKS];
        let mut variance = [0.0f32; 24];
        stream_blocks::<24>(
            &self.blocks,
            TILE_BLOCKS,
            rings,
            dw_row,
            mode,
            0..0,
            |y, row| {
                let repeats = moments.repeats[y];
                if let Some(quant) = fixed {
                    for x in fresh(repeats, TILE_BLOCKS) {
                        let facts = &tile[y].facts[x];
                        let [[sr, sg, sb], max_d, min_d, _] = facts.small;
                        let input = &mut in_row_i16[x * 10..][..10];
                        input[0] = sr << 1;
                        input[1] = sg << 1;
                        input[2] = sb << 1;
                        for i in 0..3 {
                            input[3 + i] = max_d[i] << 5;
                            input[6 + i] = min_d[i] << 5;
                        }
                        input[9] = i16::from(facts.green_range) << 5;
                    }
                    fill_repeated_columns_i16(&mut in_row_i16, 10, repeats);
                    if simd::conv_relu_i16_prequant(&in_row_i16, &tile_bias, repeats, quant, row) {
                        fill_repeats::<24>(row, repeats);
                        return repeats;
                    }
                }
                for x in fresh(repeats, TILE_BLOCKS) {
                    let (facts, input) = (&tile[y].facts[x], &mut in_row[x * 10..][..10]);
                    input[..9].copy_from_slice(&facts.scaled()[..9]);
                    input[9] = f32::from(facts.green_range) * INV_255;
                }
                fill_repeated_columns(&mut in_row, 10, repeats);
                self.stem
                    .conv_relu_with_bias_mode::<24>(&in_row, &tile_bias, repeats, mode, row);
                repeats
            },
            &mut |y, row| {
                let mean = &mut row_means[y];
                simd::max_sum_row(row, &mut max0, mean);
                *mean = mean.map(|sum| sum * ROW_WEIGHT);
                for (sum, deviation) in variance.iter_mut().zip(deviation(row, mean)) {
                    *sum += deviation * deviation;
                }
                avg_pool_row_accum(row, y, 4, 24, middle);
            },
        );
        let [_, mean0] = max_mean::<24>(row_means.as_flattened());
        let between = deviation(row_means.as_flattened(), &mean0);
        let deviation0: [f32; 24] =
            std::array::from_fn(|c| (variance[c] * ROW_WEIGHT + between[c] * between[c]).sqrt());
        avg_pool(middle, 16, 4, 24, coarse);

        let [max1, mean1] = max_mean::<24>(middle);
        let [max2, mean2] = max_mean::<24>(coarse);
        let mut spatial = [0.0f32; 264];
        spatial[0..24].copy_from_slice(&max0);
        spatial[24..48].copy_from_slice(&mean0);
        spatial[48..72].copy_from_slice(&deviation0);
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
        simd::silu_in_place(&mut embedding);
        let (out, logit) = out.split_at_mut(64);
        self.fuse_norm.apply(&embedding, out);
        self.logit.apply(out, logit);
    }
}

#[derive(Debug, Clone)]
struct Stage {
    project: Dense,
    project_i8: Option<simd::QuantI8>,
    residual: ResBlock,
}

impl Stage {
    fn read(reader: &mut Reader, inputs: usize, outputs: usize) -> Result<Self> {
        let project = Dense::read(reader, inputs, outputs)?;
        let project_i8 = (inputs.is_multiple_of(8) && outputs.is_multiple_of(8))
            .then(|| simd::QuantI8::from_weight_io(&project.weight, inputs, outputs));
        Ok(Self {
            project,
            project_i8,
            residual: ResBlock::read(reader, outputs)?,
        })
    }

    /// Run one stage over a `side x side` map, writing its 2x2 means to
    /// `pooled`, and return the maximum and mean per channel.
    fn eval<const C: usize>(
        &self,
        side: usize,
        fill: impl FnMut(usize, &mut [f32]) -> u64,
        rings: &mut [AlignedFloats],
        dw_row: &mut [f32],
        mode: Mode,
        mut pooled: Option<&mut [f32]>,
    ) -> [[f32; C]; 2] {
        let mut max = [f32::NEG_INFINITY; C];
        let mut sum = [0.0f32; C];
        stream_blocks::<C>(
            std::slice::from_ref(&self.residual),
            side,
            rings,
            dw_row,
            mode,
            0..0,
            fill,
            &mut |y, row| {
                add_row(row, &mut max, &mut sum);
                if let Some(pooled) = &mut pooled {
                    avg_pool_row_accum(row, y, 2, C, pooled);
                }
            },
        );
        let weight = 1.0 / (side * side) as f32;
        [max, sum.map(|sum| sum * weight)]
    }

    /// Project a row of an earlier stage's pooled `map`.
    fn project_row<const C: usize>(&self, map: &[f32], y: usize, out: &mut [f32], mode: Mode) {
        let row_len = out.len() / self.project.outputs * self.project.inputs;
        let row = &map[y * row_len..][..row_len];
        if mode == Mode::Fast
            && let Some(quant) = &self.project_i8
            && simd::conv_relu_i8(row, &self.project.bias, 0, quant, out)
        {
            return;
        }
        self.project
            .conv_relu_with_bias::<C>(row, &self.project.bias, 0, out);
    }
}

#[derive(Debug, Clone)]
pub(super) struct StructV2 {
    pub stem: Stem,
    /// Pre-scaled Stage-1 weights matching fixed-point integer stem inputs.
    stem_fixed_i16: Option<simd::QuantI16>,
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
        let ([wr, wg, wb], stem_bias) = stem.weights();
        let mut bound = 0.0f32;
        for c in 0..8 {
            bound = bound.max(stem_bias[c].abs() + wr[c].abs() + wg[c].abs() + wb[c].abs());
        }
        let folded = folded.into_boxed_slice();
        let stem_fixed_i16 = (bound.is_finite() && bound <= 2.0).then(|| {
            const DIVISORS: [f32; 29] = [
                4080.0,
                4080.0,
                4080.0,
                4080.0,
                4080.0,
                4080.0,
                4080.0,
                4080.0,
                4080.0,
                2040.0,
                2040.0,
                2040.0,
                4096.0,
                4096.0,
                4096.0,
                2048.0,
                2048.0,
                2048.0,
                4096.0 / 15.0,
                4096.0 / 15.0,
                4096.0 / 15.0,
                2048.0,
                2048.0,
                2048.0,
                2048.0,
                2048.0,
                2048.0,
                2048.0,
                2048.0,
            ];
            let mut scaled = vec![0.0f32; folded.len()];
            for ci in 0..29 {
                let inv = 1.0 / DIVISORS[ci];
                for co in 0..16 {
                    scaled[ci * 16 + co] = folded[ci * 16 + co] * inv;
                }
            }
            simd::QuantI16::from_weight_io(&scaled, 29, 16)
        });
        let stage1 = Stage {
            project: Dense {
                inputs: 29,
                outputs: 16,
                weight: folded.clone(),
                bias: bias.into_boxed_slice(),
                quant_i16: Some(simd::QuantI16::from_weight_io(&folded, 29, 16)),
            },
            project_i8: None,
            residual: ResBlock::read(reader, 16)?,
        };
        Ok(Self {
            stem,
            stem_fixed_i16,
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
        mode: Mode,
        scratch: &mut Scratch,
        out: &mut [f32],
    ) {
        let Scratch {
            maps: [even, odd],
            rings,
            dw_row,
            d,
            high_pass,
        } = scratch;
        let context = high_pass_context(tile, moments, d, high_pass);
        let mut tile_bias = [0.0f32; 16];
        for o in 0..16 {
            tile_bias[o] = self.stages[0].project.bias[o]
                - self.stage1_mean_d[0][o] * context[0]
                - self.stage1_mean_d[1][o] * context[1]
                - self.stage1_mean_d[2][o] * context[2];
        }

        let [first, second, third, fourth] = &self.stages;
        let mut in_row = [0.0f32; TILE_BLOCKS * 29];
        let mut in_row_i16 = [0i16; TILE_BLOCKS * 29];
        let fixed = (mode == Mode::Fast)
            .then_some(self.stem_fixed_i16.as_ref())
            .flatten();
        let mut stage1: [[f32; 16]; 2] = first.eval(
            64,
            |y, row| {
                // The high pass reads the neighbours of each block.
                let around = y.saturating_sub(1)..=(y + 1).min(TILE_BLOCKS - 1);
                let same = around.fold(!0, |all, y| all & moments.repeats[y]);
                let repeats = blur_repeats(same, TILE_BLOCKS);
                if let Some(quant) = fixed {
                    stem_ints_row_fixed(
                        &tile[y],
                        &context,
                        y,
                        d,
                        high_pass,
                        repeats,
                        &mut in_row_i16,
                    );
                    if simd::conv_relu_i16_prequant(&in_row_i16, &tile_bias, repeats, quant, row) {
                        fill_repeats::<16>(row, repeats);
                        return repeats;
                    }
                }
                stem_input_row(&tile[y], &context, y, d, high_pass, repeats, &mut in_row);
                fill_repeated_columns(&mut in_row, 29, repeats);
                first
                    .project
                    .conv_relu_with_bias_mode::<16>(&in_row, &tile_bias, repeats, mode, row);
                repeats
            },
            rings,
            dw_row,
            mode,
            Some(even),
        );
        let stage2: [[f32; 24]; 2] = second.eval(
            32,
            |y, row| {
                second.project_row::<24>(even, y, row, mode);
                0
            },
            rings,
            dw_row,
            mode,
            Some(odd),
        );
        let mut stage3: [[f32; 32]; 2] = third.eval(
            16,
            |y, row| {
                third.project_row::<32>(odd, y, row, mode);
                0
            },
            rings,
            dw_row,
            mode,
            Some(even),
        );
        let stage4: [[f32; 48]; 2] = fourth.eval(
            8,
            |y, row| {
                fourth.project_row::<48>(even, y, row, mode);
                0
            },
            rings,
            dw_row,
            mode,
            None,
        );

        let mut film_in = [0.0f32; 108];
        film_in[0..96].copy_from_slice(stage4.as_flattened());
        film_in[96..108].copy_from_slice(&context);
        let normalized: [f32; 108] = self.film_norm.eval(&film_in);
        let mut hidden: [f32; 64] = self.film_hidden.eval(&normalized);
        simd::silu_in_place(&mut hidden);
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

// How far each block sits from the mean of its 3x3 neighbourhood, which holds
// 4, 6 or 9 blocks.  In units of a 36th, that is exact.
pub(super) const HIGH_PASS_UNIT: f32 = INV_4080 / 36.0;
/// The graph's own BT.601 weights, unlike goresan's BT.709 luma.
pub(super) const LUMA: [f32; 3] = [0.299, 0.587, 0.114];
/// Limit of the channel differences over their deviation.
pub(super) const SOFT_CLAMP: f32 = 15.0;

/// Fill the channel differences and the high pass of a tile, and return the 12
/// page-context features of `struct_v2`.
fn high_pass_context(
    tile: &Tile<'_>,
    moments: &Moments,
    d: &mut [i32],
    high_pass: &mut [i32],
) -> [f32; 12] {
    for (row, d) in tile.iter().zip(&mut d.as_chunks_mut::<D_ROW>().0[1..]) {
        for (facts, d) in row.facts.iter().zip(d[3..].as_chunks_mut::<3>().0) {
            let [red, green, blue] = facts.small[0].map(i32::from);
            *d = [red - green, green - blue, red - blue];
        }
    }

    let mut high_pass_sum = [0i32; 3];
    for (y, high_pass) in high_pass
        .as_chunks_mut::<{ TILE_BLOCKS * 3 }>()
        .0
        .iter_mut()
        .enumerate()
    {
        let row = |y: usize| -> &[i32] { &d[y * D_ROW..][..D_ROW] };
        let (above, here, below) = (row(y), row(y + 1), row(y + 2));
        let inside = if y == 0 || y + 1 == TILE_BLOCKS { 6 } else { 9 };
        simd::high_pass_row(above, here, below, inside, high_pass);
        for block in high_pass.as_chunks::<3>().0 {
            for i in 0..3 {
                high_pass_sum[i] += block[i];
            }
        }
    }
    let mean_high_pass = high_pass_sum.map(|sum| sum as f32 * (HIGH_PASS_UNIT * CELL_WEIGHT));

    let mut context = [0.0; 12];
    context[..3].copy_from_slice(&moments.mean_d);
    context[3..6].copy_from_slice(&moments.var_d.map(|variance| (variance + 1e-8).sqrt()));
    context[6..9].copy_from_slice(&mean_high_pass);
    context[9..].copy_from_slice(&moments.range_d);
    context
}

/// Fill the packed fixed-point Stage-1 inputs for `struct_v2`.
fn stem_ints_row_fixed(
    row: &BlockRow<'_>,
    context: &[f32; 12],
    y: usize,
    d: &[i32],
    high_pass: &[i32],
    repeats: u64,
    input: &mut [i16],
) {
    let d = &d[(y + 1) * D_ROW + 3..][..TILE_BLOCKS * 3];
    let high_pass = &high_pass[y * TILE_BLOCKS * 3..][..TILE_BLOCKS * 3];
    let mean_hp = [context[6], context[7], context[8]];
    for x in fresh(repeats, TILE_BLOCKS) {
        let facts = &row.facts[x];
        let [[sr, sg, sb], max_d, min_d, quarter_mid] = facts.small;
        let mean = [sr, sg, sb].map(|v| f32::from(v) * INV_4080);
        let luma = 0.299 * mean[0] + 0.587 * mean[1] + 0.114 * mean[2];
        let out = &mut input[x * 29..][..29];
        out[0] = sr;
        out[1] = sg;
        out[2] = sb;
        for i in 0..3 {
            out[3 + i] = max_d[i] << 4;
            out[6 + i] = min_d[i] << 4;
            out[9 + i] = quarter_mid[i] << 3;
        }
        let d_row = &d[x * 3..x * 3 + 3];
        for i in 0..3 {
            let d_norm = d_row[i] as f32 * INV_4080;
            out[12 + i] = round_to_i16(d_norm * luma * 4096.0);
            out[15 + i] = round_to_i16(high_pass[x * 3 + i] as f32 * HIGH_PASS_UNIT * 2048.0);
            let k = 15.0 * (mean_hp[i] + 0.008);
            out[18 + i] = round_to_i16(4096.0 * d_norm / (d_norm.abs() + k));
        }
        for i in 0..8 {
            out[21 + i] = round_to_i16(row.struct_max[x][i] * 2048.0);
        }
    }
    fill_repeated_columns_i16(input, 29, repeats);
}

/// Fill the folded 29 input channels of `struct_v2` for the blocks of one row
/// that are not in `repeats`.
fn stem_input_row(
    row: &BlockRow<'_>,
    context: &[f32; 12],
    y: usize,
    d: &[i32],
    high_pass: &[i32],
    repeats: u64,
    input: &mut [f32],
) {
    let d = &d[(y + 1) * D_ROW + 3..][..TILE_BLOCKS * 3];
    let high_pass = &high_pass[y * TILE_BLOCKS * 3..][..TILE_BLOCKS * 3];
    let inv_deviation = std::array::from_fn(|i| 1.0 / (context[6 + i] + 0.008));
    simd::struct_inputs_row(
        row.facts,
        row.struct_max,
        d,
        high_pass,
        inv_deviation,
        repeats,
        input,
    );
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

/// Head statistics using only the `turbo` part of each tile vector.  The
/// other two backbones are replaced by their fold means, which makes this a
/// cheap early-exit test rather than a full page score.
#[derive(Clone, Copy)]
pub(super) struct TurboHeadScore {
    pub avg_logit: f32,
    pub min_logit: f32,
    pub max_logit: f32,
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

    pub(super) fn eval_turbo_partial(&self, tiles: &[[f32; VECTOR]]) -> TurboHeadScore {
        const START: usize = 33;
        const LEN: usize = 65;
        let inv_n = 1.0 / tiles.len() as f32;
        let mut p_mean = [0.0f32; LEN];
        let mut p_max = [f32::NEG_INFINITY; LEN];
        let mut p_min = [f32::INFINITY; LEN];
        for tile in tiles {
            for d in 0..LEN {
                let v = tile[START + d];
                p_mean[d] += v;
                p_max[d] = p_max[d].max(v);
                p_min[d] = p_min[d].min(v);
            }
        }
        for mean in &mut p_mean {
            *mean *= inv_n;
        }
        let all_constant = tiles.len() == 1 || p_max == p_min;
        let mut sum_logit = 0.0f32;
        let mut max_logit = f32::NEG_INFINITY;
        let mut min_logit = f32::INFINITY;
        for (index, fold) in self.folds.iter().enumerate() {
            let mut raw = fold.bias;
            if all_constant {
                for (ld, &mean) in p_mean.iter().enumerate() {
                    let d = START + ld;
                    let z = (mean - fold.mean[d]) * fold.scale[d];
                    raw += z * fold.weight[2 * VECTOR + d];
                }
            } else {
                let scales = &fold.scale[START..][..LEN];
                let alpha: [f32; LEN] = std::array::from_fn(|ld| 2.0 * scales[ld]);
                let extreme: [f32; LEN] = std::array::from_fn(|ld| {
                    if scales[ld] >= 0.0 {
                        p_max[ld]
                    } else {
                        p_min[ld]
                    }
                });
                let mut exp_sum = [0.0f32; LEN];
                for tile in tiles {
                    simd::add_exp_row(&tile[START..][..LEN], &alpha, &extreme, &mut exp_sum);
                }
                for (ld, &mean) in p_mean.iter().enumerate() {
                    let d = START + ld;
                    let scale = fold.scale[d];
                    let z = (mean - fold.mean[d]) * scale;
                    if p_max[ld] == p_min[ld] {
                        raw += z * fold.weight[2 * VECTOR + d];
                    } else {
                        let extreme = if scale >= 0.0 { p_max[ld] } else { p_min[ld] };
                        let max_delta = (extreme - mean) * scale;
                        let exp_mean = (exp_sum[ld] * inv_n).max(1e-12);
                        let lse = max_delta + exp_mean.ln() / 2.0;
                        raw += lse * fold.weight[d]
                            + max_delta * fold.weight[VECTOR + d]
                            + z * fold.weight[2 * VECTOR + d];
                    }
                }
            }
            let logit = (self.gain[index] * raw + self.offset[index]) / 3.0;
            if !logit.is_finite() {
                return TurboHeadScore {
                    avg_logit: f32::NAN,
                    min_logit: f32::NAN,
                    max_logit: f32::NAN,
                };
            }
            sum_logit += logit;
            min_logit = min_logit.min(logit);
            max_logit = max_logit.max(logit);
        }
        TurboHeadScore {
            avg_logit: sum_logit / FOLDS as f32,
            min_logit,
            max_logit,
        }
    }

    pub(super) fn eval(&self, tiles: &[[f32; VECTOR]]) -> [f32; FOLDS] {
        debug_assert!(!tiles.is_empty());
        let tile_weight = 1.0 / tiles.len() as f32;
        let mut p_mean = [0.0f32; VECTOR];
        let mut p_max = [f32::NEG_INFINITY; VECTOR];
        let mut p_min = [f32::INFINITY; VECTOR];
        simd::head_patch_stats(tiles, &mut p_mean, &mut p_max, &mut p_min);
        let all_constant = tiles.len() == 1 || p_max == p_min;
        let mut alpha = [0.0f32; VECTOR];
        let mut x_ext = [0.0f32; VECTOR];
        let mut exp_sum = [0.0f32; VECTOR];
        let mut fold_scores = [0.0f32; FOLDS];
        for (index, fold) in self.folds.iter().enumerate() {
            let mut raw = fold.bias;
            if all_constant {
                for d in 0..VECTOR {
                    let z = (p_mean[d] - fold.mean[d]) * fold.scale[d];
                    raw += z * fold.weight[2 * VECTOR + d];
                }
            } else {
                for d in 0..VECTOR {
                    let scale = fold.scale[d];
                    alpha[d] = 2.0 * scale;
                    x_ext[d] = if scale >= 0.0 { p_max[d] } else { p_min[d] };
                }
                simd::head_lse_exp_sum(tiles, &alpha, &x_ext, &mut exp_sum);
                for d in 0..VECTOR {
                    let scale = fold.scale[d];
                    let z_mean = (p_mean[d] - fold.mean[d]) * scale;
                    if p_max[d] == p_min[d] {
                        raw += z_mean * fold.weight[2 * VECTOR + d];
                    } else {
                        let max_delta = (x_ext[d] - p_mean[d]) * scale;
                        let exp_mean = (exp_sum[d] * tile_weight).max(1e-12);
                        let lse = max_delta + exp_mean.ln() / 2.0;
                        raw += lse * fold.weight[d]
                            + max_delta * fold.weight[VECTOR + d]
                            + z_mean * fold.weight[2 * VECTOR + d];
                    }
                }
            }
            fold_scores[index] = ((self.gain[index] * raw + self.offset[index]) / 3.0).tanh();
        }
        fold_scores
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_floats_have_the_length_asked_for() {
        for len in [1, 7, 24, 6144] {
            let floats = AlignedFloats::zeros(len);
            assert_eq!(floats.len(), len);
            #[cfg(target_arch = "x86_64")]
            assert_eq!(floats.as_ptr().align_offset(32), 0);
        }
    }

    #[test]
    fn sums_over_a_tile_do_not_drift() {
        let row = [0.1f32; TILE_BLOCKS * 16];
        let (mut max, mut sum) = ([f32::NEG_INFINITY; 16], [0.0; 16]);
        for _ in 0..TILE_BLOCKS {
            add_row(&row, &mut max, &mut sum);
        }
        let want = 0.1f32 * TILE_CELLS as f32;
        let naive: f32 = [0.1f32; TILE_CELLS].iter().sum();
        assert_eq!(max, [0.1; 16]);
        assert!((naive - want).abs() > 1e-2, "{naive}");
        assert!(sum.iter().all(|sum| (sum - want).abs() < 2e-3), "{sum:?}");
    }

    #[test]
    fn blocks_repeat_only_if_every_network_input_does() {
        let mut blocks = Blocks::default();
        blocks.resize(TILE_BLOCKS);
        // Not solid, so equal facts alone decide nothing.
        blocks.facts[2].green_range = 1;
        blocks.avx8[5][3] = 1.0;
        blocks.struct_max[9][7] = 1.0;
        let row = blocks.row(0);
        let fresh: Vec<_> = (1..TILE_BLOCKS).filter(|&x| !row.repeats_left(x)).collect();
        assert_eq!(fresh, [2, 3, 5, 6, 9, 10]);
    }

    #[test]
    fn moments_from_facts_are_checked_before_the_other_backbones_use_them() {
        let mut blocks = Blocks::default();
        blocks.resize(TILE_CELLS);
        let stale = std::array::from_fn(|y| blocks.row(y * TILE_BLOCKS));
        let moments = Moments::new(&stale);
        // The full pass finds that block 5 of the first row differs after all.
        blocks.avx8[5][3] = 1.0;
        let tile = std::array::from_fn(|y| blocks.row(y * TILE_BLOCKS));
        let checked = moments.for_every_backbone(&tile);
        assert_eq!(moments.repeats[0], !1);
        assert_eq!(checked.repeats[0], !1 & !(0b11 << 5));
        assert_eq!(checked.repeats[1], !1);
    }

    /// Two chained blocks over a map with runs of equal columns must not depend
    /// on being told about the runs.
    #[test]
    fn repeated_columns_match_computed_ones() {
        const C: usize = 16;
        let mut state = 1u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        let mut floats = |count: usize| -> Box<[f32]> {
            (0..count)
                .map(|_| next() as f32 / (1 << 23) as f32 - 1.0)
                .collect()
        };
        let blocks: [ResBlock; 2] = std::array::from_fn(|_| {
            let weight = floats(C * C);
            let pointwise_i8 = simd::QuantI8::from_weight_io(&weight, C, C);
            ResBlock {
                scale: floats(C),
                depthwise: floats(9 * C),
                depthwise_bias: floats(C),
                pointwise: Dense {
                    inputs: C,
                    outputs: C,
                    weight,
                    bias: floats(C),
                    quant_i16: None,
                },
                pointwise_bias_folded: floats(C),
                pointwise_i8: Some(pointwise_i8),
            }
        });
        for side in [2, 5, 16, 64] {
            for run in [2, 7, 20, 64] {
                // Runs that shift by a column now and then, so rows differ.
                let start = |x: usize, y: usize| (x + y / 5) / run;
                let palette = floats(80 * C);
                let run_blocks = |tell: bool| {
                    let mut rings: [AlignedFloats; 3] =
                        std::array::from_fn(|_| AlignedFloats::zeros(3 * side * C));
                    rings.iter_mut().for_each(|ring| ring.fill(f32::NAN));
                    let mut out = Vec::new();
                    stream_blocks::<C>(
                        &blocks,
                        side,
                        &mut rings,
                        &mut vec![0.0; side * C],
                        Mode::Fp32,
                        0..0,
                        |y, row| {
                            for (x, pixel) in row.as_chunks_mut::<C>().0.iter_mut().enumerate() {
                                pixel.copy_from_slice(&palette[start(x, y) * C..][..C]);
                            }
                            (1..side)
                                .filter(|&x| tell && start(x, y) == start(x - 1, y))
                                .fold(0, |bits, x| bits | 1 << x)
                        },
                        &mut |_, row| out.extend(row.iter().map(|v| v.to_bits())),
                    );
                    out
                };
                let want = run_blocks(false);
                assert_eq!(want.len(), side * side * C);
                assert!(run_blocks(true) == want, "side {side} run {run}");
            }
        }
    }
}
