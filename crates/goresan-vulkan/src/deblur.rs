use std::sync::Arc;

use mangafilters::deblur::{Gaussian, LUMA_WEIGHTS, Method, Params, Plan, SampleFormat};

use crate::runtime::{Batch, Buffer, Core, Grid, Pipeline, Readback};
use crate::{Device, Error, Plane, Result};

pub(super) struct Pipelines {
    prepare: Pipeline,
    blur: Pipeline,
    sobel: Pipeline,
    blend: Pipeline,
    store: Pipeline,
}

impl Pipelines {
    pub(super) fn new(core: &Arc<Core>) -> Result<Self> {
        Ok(Self {
            prepare: Pipeline::new(core, include_bytes!("../shaders/deblur_prepare.spv"), 4, 13)?,
            blur: Pipeline::new(core, include_bytes!("../shaders/deblur_blur.spv"), 4, 14)?,
            sobel: Pipeline::new(core, include_bytes!("../shaders/deblur_sobel.spv"), 2, 9)?,
            blend: Pipeline::new(core, include_bytes!("../shaders/deblur_blend.spv"), 3, 12)?,
            store: Pipeline::new(core, include_bytes!("../shaders/deblur_store.spv"), 4, 9)?,
        })
    }
}

impl Device {
    /// Restore the luma of a Gray/Y plane or tightly interleaved RGB.
    pub fn deblur(
        &self,
        source: &Plane,
        channels: u32,
        format: SampleFormat,
        params: &Params,
    ) -> Result<Plane> {
        self.check_device(source)?;
        params
            .validate()
            .map_err(|error| Error::DeblurParameters(error.message()))?;
        let plan = Plan::new(params, format).ok_or(Error::SampleFormat)?;
        let layout = source.layout;
        if cfg!(target_endian = "big") || plan.quantisation.bytes as u32 != layout.sample_bytes {
            return Err(Error::SampleFormat);
        }
        let width = layout.pixel_width(channels)?;
        let height = layout.height;
        let bytes = u64::from(width) * u64::from(height) * 4;
        let core = &self.0.core;
        let luma = Buffer::scratch(core, bytes)?;
        let scratch = Buffer::scratch(core, bytes)?;
        let mask = Buffer::scratch(core, bytes)?;
        let candidate = Buffer::scratch(core, bytes)?;
        let extra = (plan.method == Method::Deconvolution)
            .then(|| Buffer::scratch(core, bytes))
            .transpose()?;
        let range = Readback::new(core, 4)?;
        let output = self.0.output(source)?;
        let gaussian = Kernel::new(core, &plan.gaussian)?;
        let prefilter = Kernel::new(core, &plan.prefilter)?;
        let mask_blur = Kernel::new(core, &plan.mask_blur)?;
        let passes = if extra.is_some() {
            8 + 4 * plan.iterations
        } else {
            10
        };
        self.0.compute(passes, |batch| {
            let grid = Grid::new(width * height);
            let run = Passes {
                batch,
                grid,
                width,
                height,
                plan: &plan,
                pipelines: &self.0.deblur,
            };
            let quant = plan.quantisation;
            let max = if quant.float {
                1.0
            } else {
                quant.max_value as f32
            };
            let [r, g, b] = LUMA_WEIGHTS.map(f32::to_bits);
            if channels == 3 {
                batch.clear(&range.target);
            }
            batch.compute_barrier();
            batch.dispatch(
                &run.pipelines.prepare,
                grid,
                [&source.buffer, &luma, &candidate, &range.target],
                [
                    grid.units,
                    grid.stride,
                    width,
                    layout.pitch,
                    layout.sample_bytes,
                    channels,
                    u32::from(extra.is_some()),
                    quant.scale.to_bits(),
                    max.to_bits(),
                    plan.blend.pedestal.to_bits(),
                    r,
                    g,
                    b,
                ],
            )?;
            batch.compute_barrier();

            let restored = if let Some(extra) = &extra {
                let (mut old, mut new) = (&candidate, extra);
                for _ in 0..plan.iterations {
                    // Form the ratio from the blurred estimate and refine the estimate.
                    run.blur_pair(&gaussian, [old, &scratch, &mask, &luma], 2)?;
                    run.blur_pair(&gaussian, [&mask, &scratch, new, old], 3)?;
                    std::mem::swap(&mut old, &mut new);
                }
                old
            } else {
                run.blur_pair(&gaussian, [&luma, &scratch, &candidate, &luma], 1)?;
                &candidate
            };

            run.blur_pair(&prefilter, [&luma, &scratch, &mask, &luma], 0)?;
            run.sobel(&mask, &scratch)?;
            run.blur_pair(&mask_blur, [&scratch, &mask, &scratch, &luma], 0)?;
            run.blend(&luma, restored, &scratch)?;

            let words_per_row = layout.pitch / 4;
            let store = Grid::new(words_per_row * height);
            batch.dispatch(
                &run.pipelines.store,
                store,
                [&source.buffer, &luma, restored, &output.buffer],
                [
                    store.units,
                    store.stride,
                    width,
                    words_per_row,
                    layout.sample_bytes,
                    channels,
                    quant.scale.to_bits(),
                    (quant.inverse as f32).to_bits(),
                    max.to_bits(),
                ],
            )?;
            if channels == 3 {
                range.finish(batch);
            } else if output.buffer.is_direct() {
                batch.host_barrier();
            }
            Ok(())
        })?;
        if channels == 3 && range.read(|bytes| bytes != [0; 4])? {
            return Err(Error::DeblurSampleRange);
        }
        Ok(output)
    }
}

struct Kernel<'a> {
    gaussian: &'a Gaussian,
    weights: Buffer,
}

impl<'a> Kernel<'a> {
    fn new(core: &Arc<Core>, gaussian: &'a Gaussian) -> Result<Self> {
        Ok(Self {
            gaussian,
            weights: Buffer::words(core, gaussian.taps().iter().map(|weight| weight.to_bits()))?,
        })
    }
}

struct Passes<'a> {
    batch: &'a Batch<'a>,
    grid: Grid,
    width: u32,
    height: u32,
    plan: &'a Plan,
    pipelines: &'a Pipelines,
}

impl Passes<'_> {
    fn blur_pair(
        &self,
        kernel: &Kernel<'_>,
        [source, scratch, destination, auxiliary]: [&Buffer; 4],
        mode: u32,
    ) -> Result<()> {
        let run = |input, output, aux, direction, radius, mode| {
            self.batch.dispatch(
                &self.pipelines.blur,
                self.grid,
                [input, &kernel.weights, output, aux],
                [
                    self.grid.units,
                    self.grid.stride,
                    self.width,
                    self.height,
                    radius as u32,
                    kernel.gaussian.count() as u32,
                    mode,
                    direction,
                    self.plan.strength.to_bits(),
                    self.plan.blend.pedestal.to_bits(),
                    self.plan.blend.division_floor.to_bits(),
                    self.width,
                    self.width,
                    self.width,
                ],
            )?;
            self.batch.compute_barrier();
            Ok(())
        };
        run(
            source,
            scratch,
            source,
            0,
            kernel.gaussian.horizontal_radius(),
            0,
        )?;
        run(
            scratch,
            destination,
            auxiliary,
            1,
            kernel.gaussian.vertical_radius(),
            mode,
        )
    }

    fn sobel(&self, source: &Buffer, output: &Buffer) -> Result<()> {
        self.batch.dispatch(
            &self.pipelines.sobel,
            self.grid,
            [source, output],
            [
                self.grid.units,
                self.grid.stride,
                self.width,
                self.height,
                self.plan.mask.threshold.to_bits(),
                self.plan.mask.ramp.to_bits(),
                (1.0 / self.plan.mask.sobel_span).to_bits(),
                self.width,
                self.width,
            ],
        )?;
        self.batch.compute_barrier();
        Ok(())
    }

    fn blend(&self, luma: &Buffer, candidate: &Buffer, mask: &Buffer) -> Result<()> {
        let columns = self.width.div_ceil(4);
        let grid = Grid::new(columns * self.height);
        self.batch.dispatch(
            &self.pipelines.blend,
            grid,
            [luma, candidate, mask],
            [
                grid.units,
                grid.stride,
                columns,
                self.width,
                self.height,
                self.plan.blend.overshoot.to_bits(),
                self.width,
                self.width,
                self.width,
                self.plan.strength.to_bits(),
                self.plan.blend.pedestal.to_bits(),
                u32::from(self.plan.method == Method::Deconvolution),
            ],
        )?;
        self.batch.compute_barrier();
        Ok(())
    }
}
