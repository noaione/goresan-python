//! The three OGSOX v2 backbones and the page head, over `H x W x C` tensors.
//!
//! Names follow the exported graphs: `avx8`, `turbo` and `struct_v2`.  Each
//! turns one tile into an embedding and a logit; the head pools those over the
//! page.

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
/// `d` is the channel differences `(r - g, g - b, r - b)`.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(super) struct StemBlock {
    pub avx8_max: [f32; 8],
    pub avx8_mean: [f32; 8],
    pub struct_max: [f32; 8],
    /// Sum of the 16 pixel values per channel, in `0..=4080`.
    pub sum_rgb: [u16; 3],
    pub max_d: [i16; 3],
    pub min_d: [i16; 3],
    /// Largest `|max(d) + min(d)|` among the four 2x2 quarters, in `0..=510`.
    pub quarter_mid: [u16; 3],
    /// The colour of a block whose 16 pixels are identical.
    pub solid: Option<[u8; 3]>,
    pub green_range: u8,
}

const _: () = assert!(std::mem::size_of::<StemBlock>() == 128);

impl StemBlock {
    #[inline]
    pub(super) fn mean_rgb(&self) -> [f32; 3] {
        self.sum_rgb.map(|sum| f32::from(sum) * INV_4080)
    }

    #[inline]
    pub(super) fn max_d_f32(&self) -> [f32; 3] {
        self.max_d.map(|v| f32::from(v) * INV_255)
    }

    #[inline]
    pub(super) fn min_d_f32(&self) -> [f32; 3] {
        self.min_d.map(|v| f32::from(v) * INV_255)
    }

    #[inline]
    pub(super) fn quarter_mid_f32(&self) -> [f32; 3] {
        self.quarter_mid.map(|v| f32::from(v) * INV_255)
    }

    #[inline]
    pub(super) fn green_range_f32(&self) -> f32 {
        f32::from(self.green_range) * INV_255
    }
}

/// 64 borrowed row slices of 64 blocks each, so aligned tiles read straight
/// out of the block ring without copying.
pub(super) type Tile<'a> = [&'a [StemBlock]; TILE_BLOCKS];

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

impl ResBlock {
    fn read(reader: &mut Reader, channels: usize) -> Result<Self> {
        Ok(Self {
            scale: reader.floats(channels)?,
            depthwise: transpose(&reader.floats(channels * 9)?, channels, 9),
            depthwise_bias: reader.floats(channels)?,
            pointwise: Dense::read(reader, channels, channels)?,
        })
    }

    fn apply(&self, input: &[f32], side: usize, row_scratch: &mut [f32], out: &mut [f32]) {
        let channels = self.pointwise.inputs;
        let row_len = side * channels;
        let row_buf = &mut row_scratch[..row_len];
        for y in 0..side {
            // Stream one depthwise row through L1d directly into pointwise
            // conv + ReLU + residual, avoiding a full-tile intermediate write.
            simd::depthwise_reflect_row(
                input,
                side,
                y,
                &self.depthwise,
                &self.depthwise_bias,
                row_buf,
            );
            let row_off = y * row_len;
            simd::conv_relu_residual(
                row_buf,
                &self.pointwise.weight,
                channels,
                &self.pointwise.bias,
                &input[row_off..row_off + row_len],
                &self.scale,
                &mut out[row_off..row_off + row_len],
            );
        }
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

/// Per-channel mean of the `k` largest values, reusing `values` as scratch.
fn top_mean<const C: usize>(data: &[f32], k: usize, values: &mut [f32]) -> [f32; C] {
    let pixels = data.as_chunks::<C>().0;
    let values = &mut values[..pixels.len()];
    std::array::from_fn(|c| {
        for (value, pixel) in values.iter_mut().zip(pixels) {
            *value = pixel[c];
        }
        let split = values.len() - k;
        values.select_nth_unstable_by(split, f32::total_cmp);
        values[split..].iter().sum::<f32>() / k as f32
    })
}

fn silu_in_place(values: &mut [f32]) {
    for value in values {
        *value /= 1.0 + (-*value).exp();
    }
}

fn soft_clamp(value: f32, limit: f32) -> f32 {
    limit * value / (value.abs() + limit)
}

fn differences([r, g, b]: [f32; 3]) -> [f32; 3] {
    [r - g, g - b, r - b]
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

/// Buffers for one tile, reused over a page.
pub(super) struct Scratch {
    input: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    /// Single row buffer for streaming `ResBlock` depthwise output in L1d.
    row: Vec<f32>,
    d: Vec<[f32; 3]>,
    high_pass: Vec<[f32; 3]>,
    top: [f32; 256],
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
            d: vec![[0.0; 3]; TILE_CELLS],
            high_pass: vec![[0.0; 3]; TILE_CELLS],
            top: [0.0; 256],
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

    pub(super) fn eval(&self, tile: &Tile<'_>, scratch: &mut Scratch, out: &mut [f32]) {
        const FULL: usize = TILE_CELLS * 16;
        let Scratch {
            input,
            a,
            b,
            c,
            row,
            ..
        } = scratch;
        let input = &mut input[..FULL];
        let mut stem_mean = [0.0f32; 8];
        let mut abs_mean = [0.0f32; 8];
        for (block, input) in tile
            .iter()
            .flat_map(|row| row.iter())
            .zip(input.as_chunks_mut::<16>().0)
        {
            let stem = self.stem.eval(block.mean_rgb());
            input[..8].copy_from_slice(&block.avx8_max);
            input[8..].copy_from_slice(&stem);
            for i in 0..8 {
                stem_mean[i] += stem[i];
                abs_mean[i] += block.avx8_mean[i];
            }
        }

        self.blocks[0].apply(input, 64, row, &mut a[..FULL]);
        self.blocks[1].apply(&a[..FULL], 64, row, &mut c[..FULL]);
        avg_pool(&c[..FULL], 64, 4, 16, &mut a[..256 * 16]);
        avg_pool(&a[..256 * 16], 16, 4, 16, &mut b[..16 * 16]);

        let [max0, mean0] = max_mean::<16>(&c[..FULL]);
        let [max1, mean1] = max_mean::<16>(&a[..256 * 16]);
        let [max2, mean2] = max_mean::<16>(&b[..16 * 16]);
        let mut features = [0.0f32; 112];
        features[0..16].copy_from_slice(&max0);
        features[16..32].copy_from_slice(&mean0);
        features[32..48].copy_from_slice(&max1);
        features[48..64].copy_from_slice(&mean1);
        features[64..80].copy_from_slice(&max2);
        features[80..96].copy_from_slice(&mean2);
        for (i, sum) in stem_mean.into_iter().enumerate() {
            features[96 + i] = sum * CELL_WEIGHT;
        }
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

    pub(super) fn eval(&self, tile: &Tile<'_>, scratch: &mut Scratch, out: &mut [f32]) {
        const FULL: usize = TILE_CELLS * 24;
        let Scratch {
            input,
            a,
            b,
            c,
            row,
            top,
            ..
        } = scratch;

        let mut sum_rgb = [0u32; 3];
        for row in tile {
            for block in *row {
                for i in 0..3 {
                    sum_rgb[i] += u32::from(block.sum_rgb[i]);
                }
            }
        }
        let inv_total = INV_4080 * CELL_WEIGHT;
        let mean_rgb = sum_rgb.map(|sum| sum as f32 * inv_total);
        let mean_d = differences(mean_rgb);

        let mut var_rgb = [0.0f32; 3];
        let mut var_d = [0.0f32; 3];
        let input = &mut input[..TILE_CELLS * 10];
        for (block, input) in tile
            .iter()
            .flat_map(|row| row.iter())
            .zip(input.as_chunks_mut::<10>().0)
        {
            let rgb = block.mean_rgb();
            let d = differences(rgb);
            let max_d = block.max_d_f32();
            let min_d = block.min_d_f32();
            for i in 0..3 {
                let centered_rgb = rgb[i] - mean_rgb[i];
                let centered_d = d[i] - mean_d[i];
                var_rgb[i] += centered_rgb * centered_rgb;
                var_d[i] += centered_d * centered_d;
            }
            input[0..3].copy_from_slice(&rgb);
            input[3..6].copy_from_slice(&max_d);
            input[6..9].copy_from_slice(&min_d);
            input[9] = block.green_range_f32();
        }
        let std_rgb = var_rgb.map(|sum| (sum * CELL_WEIGHT).sqrt());
        let std_d = var_d.map(|sum| (sum * CELL_WEIGHT).sqrt());

        let mut tile_bias = [0.0f32; 24];
        for o in 0..24 {
            tile_bias[o] = self.stem.bias[o]
                - self.stem_mean_d[0][o] * mean_d[0]
                - self.stem_mean_d[1][o] * mean_d[1]
                - self.stem_mean_d[2][o] * mean_d[2];
        }

        self.stem
            .conv_relu_with_bias(input, &tile_bias, &mut a[..FULL]);
        self.blocks[0].apply(&a[..FULL], 64, row, &mut c[..FULL]);
        self.blocks[1].apply(&c[..FULL], 64, row, &mut a[..FULL]);
        self.blocks[2].apply(&a[..FULL], 64, row, &mut c[..FULL]);
        let (fine, middle, coarse) = (&c[..FULL], &mut a[..256 * 24], &mut b[..16 * 24]);
        avg_pool(fine, 64, 4, 24, middle);
        avg_pool(middle, 16, 4, 24, coarse);

        let [max0, mean0] = max_mean::<24>(fine);
        let [max1, mean1] = max_mean::<24>(middle);
        let [max2, mean2] = max_mean::<24>(coarse);
        let mut spatial = [0.0f32; 264];
        spatial[0..24].copy_from_slice(&max0);
        spatial[24..48].copy_from_slice(&mean0);
        spatial[48..72].copy_from_slice(&deviation(fine, &mean0));
        spatial[72..96].copy_from_slice(&max1);
        spatial[96..120].copy_from_slice(&top_mean::<24>(middle, 8, top));
        spatial[120..144].copy_from_slice(&mean1);
        spatial[144..168].copy_from_slice(&deviation(middle, &mean1));
        spatial[168..192].copy_from_slice(&max2);
        spatial[192..216].copy_from_slice(&top_mean::<24>(coarse, 4, top));
        spatial[216..240].copy_from_slice(&mean2);
        spatial[240..264].copy_from_slice(&deviation(coarse, &mean2));
        let mut global_in = [0.0f32; 12];
        global_in[0..3].copy_from_slice(&mean_rgb);
        global_in[3..6].copy_from_slice(&std_rgb);
        global_in[6..9].copy_from_slice(&mean_d);
        global_in[9..12].copy_from_slice(&std_d);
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

    /// Runs one stage and returns its `[max, mean]`; the feature map is left
    /// in `out`.
    fn eval<const C: usize>(
        &self,
        input: &[f32],
        side: usize,
        projected: &mut [f32],
        scratch: &mut [f32],
        out: &mut [f32],
    ) -> [[f32; C]; 2] {
        self.eval_with_bias(input, &self.project.bias, side, projected, scratch, out)
    }

    fn eval_with_bias<const C: usize>(
        &self,
        input: &[f32],
        bias: &[f32],
        side: usize,
        projected: &mut [f32],
        row_scratch: &mut [f32],
        out: &mut [f32],
    ) -> [[f32; C]; 2] {
        let length = side * side * C;
        self.project
            .conv_relu_with_bias(input, bias, &mut projected[..length]);
        self.residual
            .apply(&projected[..length], side, row_scratch, &mut out[..length]);
        max_mean(&out[..length])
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

    pub(super) fn eval(&self, tile: &Tile<'_>, scratch: &mut Scratch, out: &mut [f32]) {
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
        let context = self.stem_input(tile, input, d, high_pass);
        let mut tile_bias = [0.0f32; 16];
        for o in 0..16 {
            tile_bias[o] = self.stages[0].project.bias[o]
                - self.stage1_mean_d[0][o] * context[0]
                - self.stage1_mean_d[1][o] * context[1]
                - self.stage1_mean_d[2][o] * context[2];
        }

        let mut stage1: [[f32; 16]; 2] =
            self.stages[0].eval_with_bias(input, &tile_bias, 64, a, row, c);
        avg_pool(&c[..4096 * 16], 64, 2, 16, &mut a[..1024 * 16]);
        let stage2: [[f32; 24]; 2] = self.stages[1].eval(&a[..1024 * 16], 32, b, row, c);
        avg_pool(&c[..1024 * 24], 32, 2, 24, &mut a[..256 * 24]);
        let mut stage3: [[f32; 32]; 2] = self.stages[2].eval(&a[..256 * 24], 16, b, row, c);
        avg_pool(&c[..256 * 32], 16, 2, 32, &mut a[..64 * 32]);
        let stage4: [[f32; 48]; 2] = self.stages[3].eval(&a[..64 * 32], 8, b, row, c);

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

    /// Fill the folded 29 input channels and return the 12 page-context features.
    fn stem_input(
        &self,
        tile: &Tile<'_>,
        input: &mut [f32],
        d: &mut [[f32; 3]],
        high_pass: &mut [[f32; 3]],
    ) -> [f32; 12] {
        let mut mean_range = [0i32; 3];
        let mut d_sum = [0.0f32; 3];
        for (slot, block) in d.iter_mut().zip(tile.iter().flat_map(|row| row.iter())) {
            let diff = differences(block.mean_rgb());
            *slot = diff;
            for i in 0..3 {
                d_sum[i] += diff[i];
                mean_range[i] += i32::from(block.max_d[i]) - i32::from(block.min_d[i]);
            }
        }
        let mean = d_sum.map(|sum| sum * CELL_WEIGHT);

        // How far each block sits from its 3x3 neighbourhood; split the 62x62
        // interior (constant 1/9 weight) from the 1-pixel border.
        let mut mean_high_pass = [0.0f32; 3];
        let mut variance = [0.0f32; 3];
        const INV_9: f32 = 1.0 / 9.0;
        let around = |at: usize| at.saturating_sub(1)..(at + 2).min(TILE_BLOCKS);
        for y in 0..TILE_BLOCKS {
            let row_off = y * TILE_BLOCKS;
            if (1..TILE_BLOCKS - 1).contains(&y) {
                for x in [0, TILE_BLOCKS - 1] {
                    let index = row_off + x;
                    let (rows, columns) = (around(y), around(x));
                    let weight = 1.0 / (rows.len() * columns.len()) as f32;
                    let mut sum = [0.0f32; 3];
                    for ny in rows {
                        for nd in &d[ny * TILE_BLOCKS..][columns.clone()] {
                            for (s, &v) in sum.iter_mut().zip(nd) {
                                *s += v;
                            }
                        }
                    }
                    for i in 0..3 {
                        let centered = d[index][i] - mean[i];
                        variance[i] += centered * centered;
                        let hp = (d[index][i] - sum[i] * weight).abs();
                        high_pass[index][i] = hp;
                        mean_high_pass[i] += hp;
                    }
                }
                let r0 = &d[(y - 1) * TILE_BLOCKS..][..TILE_BLOCKS];
                let r1 = &d[row_off..][..TILE_BLOCKS];
                let r2 = &d[(y + 1) * TILE_BLOCKS..][..TILE_BLOCKS];
                for x in 1..TILE_BLOCKS - 1 {
                    let index = row_off + x;
                    let cur = r1[x];
                    for i in 0..3 {
                        let sum = r0[x - 1][i]
                            + r0[x][i]
                            + r0[x + 1][i]
                            + r1[x - 1][i]
                            + cur[i]
                            + r1[x + 1][i]
                            + r2[x - 1][i]
                            + r2[x][i]
                            + r2[x + 1][i];
                        let centered = cur[i] - mean[i];
                        variance[i] += centered * centered;
                        let hp = (cur[i] - sum * INV_9).abs();
                        high_pass[index][i] = hp;
                        mean_high_pass[i] += hp;
                    }
                }
            } else {
                let rows = around(y);
                for x in 0..TILE_BLOCKS {
                    let index = row_off + x;
                    let columns = around(x);
                    let weight = 1.0 / (rows.len() * columns.len()) as f32;
                    let mut sum = [0.0f32; 3];
                    for ny in rows.clone() {
                        for nd in &d[ny * TILE_BLOCKS..][columns.clone()] {
                            for (s, &v) in sum.iter_mut().zip(nd) {
                                *s += v;
                            }
                        }
                    }
                    for i in 0..3 {
                        let centered = d[index][i] - mean[i];
                        variance[i] += centered * centered;
                        let hp = (d[index][i] - sum[i] * weight).abs();
                        high_pass[index][i] = hp;
                        mean_high_pass[i] += hp;
                    }
                }
            }
        }
        let mean_high_pass = mean_high_pass.map(|sum| sum * CELL_WEIGHT);
        let inv_mhp = mean_high_pass.map(|m| 1.0 / (m + 0.008));

        for (index, input) in input.as_chunks_mut::<29>().0.iter_mut().enumerate() {
            let block = &tile[index / TILE_BLOCKS][index % TILE_BLOCKS];
            let rgb = block.mean_rgb();
            let max_d = block.max_d_f32();
            let min_d = block.min_d_f32();
            let quarter_mid = block.quarter_mid_f32();
            // The graph's own BT.601 weights, unlike goresan's BT.709 luma.
            let luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
            for i in 0..3 {
                let dv = d[index][i];
                input[i] = rgb[i];
                input[3 + i] = max_d[i];
                input[6 + i] = min_d[i];
                input[9 + i] = quarter_mid[i];
                input[12 + i] = dv * luma;
                input[15 + i] = high_pass[index][i];
                input[18 + i] = soft_clamp(dv * inv_mhp[i], 15.0);
            }
            input[21..29].copy_from_slice(&block.struct_max);
        }

        let mut context = [0.0; 12];
        for i in 0..3 {
            context[i] = mean[i];
            context[3 + i] = (variance[i] * CELL_WEIGHT + 1e-8).sqrt();
            context[6 + i] = mean_high_pass[i];
            context[9 + i] = (mean_range[i] as f32) * INV_255 * CELL_WEIGHT;
        }
        context
    }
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
