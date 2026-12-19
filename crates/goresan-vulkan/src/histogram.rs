use mangafilters::histogram::Histogram;

use crate::runtime::{Grid, Readback};
use crate::{Device, Error, Plane, Result};

impl Device {
    /// Count native shades from a gray/Y plane or tightly interleaved RGB.
    /// Only the counter table is read back.
    pub fn histogram(
        &self,
        source: &Plane,
        channels: u32,
        bit_depth: u8,
        median: bool,
    ) -> Result<Histogram> {
        self.check_device(source)?;
        let layout = source.layout;
        if !(8..=16).contains(&bit_depth)
            || layout.sample_bytes != if bit_depth == 8 { 1 } else { 2 }
        {
            return Err(Error::SampleFormat);
        }
        let width = layout.pixel_width(channels)?;
        let bins = 1u32 << bit_depth;
        let counter = Readback::new(&self.0.core, u64::from(bins) * 4)?;
        let columns = width.div_ceil(4);
        let grid = Grid::new(columns * layout.height);

        self.0.compute(1, |batch| {
            batch.clear(&counter.target);
            batch.compute_barrier();
            batch.dispatch(
                &self.0.histogram,
                grid,
                [&source.buffer, &counter.target],
                [
                    grid.units,
                    grid.stride,
                    columns,
                    width,
                    layout.pitch,
                    bins,
                    layout.sample_bytes,
                    channels,
                    layout.height,
                    u32::from(median),
                ],
            )?;
            counter.finish(batch);
            Ok(())
        })?;

        let total = u64::from(width) * u64::from(layout.height);
        counter.read(|bytes| {
            let counts = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| u64::from(u32::from_le_bytes(word)));
            if bit_depth == 8 {
                let mut inline = [0; 256];
                inline
                    .iter_mut()
                    .zip(counts)
                    .for_each(|(bin, count)| *bin = count);
                Ok(Histogram::from_counts(inline, total))
            } else {
                Histogram::from_counts_for_range(counts.collect(), total, (bins - 1) as u16)
                    .ok_or(Error::InvalidPlane)
            }
        })?
    }
}
