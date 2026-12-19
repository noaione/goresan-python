use crate::dsp::Gaussian;
use crate::features::{Band, EDGE_BAND, EdgeFeatures, WORK_H};
use crate::image::PageImage;
use crate::simd::mean_abs_diff;

/// Up to MAX_TRIM-1 columns may be missing on each side of a seam.
pub const MAX_TRIM: usize = 3;
/// Vertical misalignment searched, in rows at WORK_H.
pub const SHIFT: usize = 6;
/// High-pass scale: ignores gradients and screentone dots.
pub const HP_SIGMA: f64 = 12.0;
/// The edge is split into this many pieces for correlation.
pub const SEGMENTS: usize = 12;
/// A piece needs this much detail on both sides to count.
pub const SEG_ACTIVITY: f64 = 6.0;
/// Pixels this much darker than the paper count as artwork.
pub const PAPER_MARGIN: f64 = 25.0;
/// Other pages needed for the distinctiveness test; with fewer, a strict fixed rule is used.
pub const MIN_POOL: usize = 16;
/// Vertical smoothing applied before the distinctiveness test.
pub const DISTINCT_SIGMA: f64 = 4.0;
pub const STRICT_SEAM_RATIO: f64 = 2.0;
pub const STRICT_CORR: f64 = 0.5;
pub const STRICT_COVERAGE: f64 = 0.2;
/// The smoothed seam strip must vary at least this much (rejects flat or halftone margins).
pub const MIN_SEAM_MACRO_STD: f64 = 6.0;
pub const MIN_SEAM_CORR: f64 = 0.25;

const ROWS: std::ops::Range<usize> = SHIFT..WORK_H - SHIFT;
const N: usize = WORK_H - 2 * SHIFT;
const REFINE: usize = 16;

#[derive(Clone, Debug)]
pub struct SeamScore {
    pub is_spread: bool,
    pub reason: &'static str,
    /// Seam difference / in-page column difference (~1 = seamless).
    pub seam_ratio: f64,
    /// Median correlation of the detail along the seam.
    pub corr: f64,
    /// Share of the (emptier) edge that is artwork.
    pub coverage: f64,
    /// Pieces of the edge with detail on both sides.
    pub segments: usize,
    /// Seam fit / best fit with any other page (smoothed); NaN when not computed.
    pub distinct: f64,
    /// Mean absolute difference across the seam.
    pub mad: f64,
    /// Columns trimmed from the left page's inner edge for the best fit.
    pub trim_left: usize,
    /// Columns trimmed from the right page's inner edge for the best fit.
    pub trim_right: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectionParams {
    pub max_distinct: f64,
    pub max_seam_ratio: f64,
    pub min_coverage: f64,
    pub min_segments: usize,
    pub height_tol: f64,
    pub min_macro_std: f64,
    pub min_corr: f64,
}

impl Default for DetectionParams {
    fn default() -> Self {
        Self {
            max_distinct: 0.7,
            max_seam_ratio: 2.5,
            min_coverage: 0.05,
            min_segments: 3,
            height_tol: 0.02,
            min_macro_std: MIN_SEAM_MACRO_STD,
            min_corr: MIN_SEAM_CORR,
        }
    }
}

fn highpass(p: &[f32]) -> Vec<f32> {
    let mut blur = vec![0.0f32; p.len()];
    Gaussian::new(HP_SIGMA).blur(p, &mut blur);
    p.iter().zip(&blur).map(|(a, b)| a - b).collect()
}

/// Vertical smoothing used by the distinctiveness test.
pub fn smooth_band(band: &Band) -> Band {
    let g = Gaussian::new(DISTINCT_SIGMA);
    let mut out = Band::zeros();
    for c in 0..EDGE_BAND {
        g.blur(band.col(c), out.col_mut(c));
    }
    out
}

fn std_dev(x: &[f32]) -> f64 {
    let n = x.len() as f64;
    let m = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    (x.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / n).sqrt()
}

/// Mean of the 4 seam-side columns from `offset`, then blurred: the blur removes
/// 2-6 px screentone dots and keeps the artwork's structure.
fn macro_strip(band: &Band, offset: usize, rows: std::ops::Range<usize>) -> Vec<f32> {
    let cols = offset..(offset + 4).min(EDGE_BAND);
    let n = cols.len() as f32;
    let strip: Vec<f32> = rows
        .map(|y| cols.clone().map(|c| band.col(c)[y]).sum::<f32>() / n)
        .collect();
    let mut out = vec![0.0f32; strip.len()];
    Gaussian::new(DISTINCT_SIGMA).blur(&strip, &mut out);
    out
}

/// Pearson correlation; 0 for a flat input.
fn pearson(x: &[f32], y: &[f32]) -> f64 {
    let n = x.len() as f64;
    let mx = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let my = y.iter().map(|&v| v as f64).sum::<f64>() / n;
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (&a, &b) in x.iter().zip(y) {
        let (da, db) = (a as f64 - mx, b as f64 - my);
        sxy += da * db;
        sxx += da * da;
        syy += db * db;
    }
    let d = sxx.sqrt() * syy.sqrt();
    if d > 1e-6 {
        (sxy / d).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Score the seam between left page `lf` and right page `rf` on its own.
///
/// Fills everything except `distinct`, which needs the other pages; `is_spread`
/// here applies the absolute checks only.
pub fn score_features(lf: &EdgeFeatures, rf: &EdgeFeatures, pr: &DetectionParams) -> SeamScore {
    let fail = |reason| SeamScore {
        is_spread: false,
        reason,
        seam_ratio: f64::INFINITY,
        corr: 0.0,
        coverage: 0.0,
        segments: 0,
        distinct: f64::NAN,
        mad: f64::INFINITY,
        trim_left: 0,
        trim_right: 0,
    };
    if !(lf.portrait() && rf.portrait()) {
        return fail("already landscape");
    }
    let diff = (lf.height as f64 - rf.height as f64).abs();
    if diff > pr.height_tol * lf.height.max(rf.height) as f64 {
        return fail("heights differ");
    }

    let (inner_l, inner_r) = (&lf.right, &rf.left);
    let mut best = (f64::INFINITY, 0usize, 0usize, 0usize);
    for ol in 0..MAX_TRIM {
        let a = &inner_l.col(ol)[ROWS];
        for orr in 0..MAX_TRIM {
            let col = inner_r.col(orr);
            for k in 0..=2 * SHIFT {
                let d = mean_abs_diff(&col[k..k + N], a);
                if d < best.0 {
                    best = (d, ol, orr, k);
                }
            }
        }
    }
    let (mad, ol, orr, k) = best;
    let a = &inner_l.col(ol)[ROWS];
    let b = &inner_r.col(orr)[k..k + N];

    let gap = ol + orr + 1;
    // upscaled low-res pages interpolate neighbouring columns, which would shrink `intra`
    let step = |height: u32, trim: usize| {
        ((gap as f64 * (WORK_H as f64 / height as f64).max(1.0)).round() as usize)
            .clamp(gap, EDGE_BAND - 1 - trim)
    };
    let intra = 0.5
        * (mean_abs_diff(inner_l.col(ol), inner_l.col(ol + step(lf.height, ol)))
            + mean_abs_diff(inner_r.col(orr), inner_r.col(orr + step(rf.height, orr))));
    let seam_ratio = mad / intra.max(1.0);

    let share = |v: &[f32], paper: f64| {
        let t = (paper - PAPER_MARGIN) as f32;
        v.iter().filter(|&&x| x < t).count() as f64 / v.len() as f64
    };
    let coverage = share(a, lf.paper).min(share(b, rf.paper));

    let (ha, hb) = (highpass(a), highpass(b));
    let step = ha.len() / SEGMENTS;
    let mut local: Vec<f64> = (0..SEGMENTS)
        .filter_map(|s| {
            let (x, y) = (&ha[s * step..(s + 1) * step], &hb[s * step..(s + 1) * step]);
            (std_dev(x) > SEG_ACTIVITY && std_dev(y) > SEG_ACTIVITY).then(|| pearson(x, y))
        })
        .collect();
    let segments = local.len();
    let corr = if local.is_empty() {
        0.0
    } else {
        median(&mut local)
    };

    let (ml, mr) = (
        macro_strip(inner_l, ol, ROWS),
        macro_strip(inner_r, orr, k..k + N),
    );
    let macro_std = std_dev(&ml).min(std_dev(&mr));
    // dense hatching can de-phase the high-pass detail across a 1-2 px trim while
    // the smoothed strip still lines up
    let hatched =
        pearson(&ml, &mr) >= 0.72 && macro_std >= 20.0 && seam_ratio <= 1.8 && corr >= 0.05;

    let mut sc = SeamScore {
        is_spread: false,
        reason: "",
        seam_ratio,
        corr,
        coverage,
        segments,
        distinct: f64::NAN,
        mad,
        trim_left: ol,
        trim_right: orr,
    };
    if lf.right_has_panel_border || rf.left_has_panel_border {
        sc.reason = "panel border near inner edge";
    } else if coverage < pr.min_coverage {
        sc.reason = "inner edge mostly blank";
    } else if macro_std < pr.min_macro_std {
        sc.reason = "seam lacks macro vertical variation (flat or uniform margin)";
    } else if segments < pr.min_segments {
        sc.reason = "too little detail along the seam";
    } else if seam_ratio > pr.max_seam_ratio {
        sc.reason = "seam does not line up";
    } else if corr < pr.min_corr && !hatched {
        sc.reason = "seam detail does not correlate";
    } else {
        sc.is_spread = true;
        sc.reason = "seam lines up";
    }
    sc
}

/// Smallest seam MAD between column `col` of one inner-edge band and any of
/// `others`, searching their trim and the shift. Locking `col` to the trim the
/// seam picked stops a white gutter sliver from matching blank pages.
/// Candidates are ranked by an unshifted comparison first and only the closest
/// few get the full search.
fn best_fit(fixed: &Band, col: usize, others: &[&Band], fixed_is_left: bool) -> f64 {
    if others.is_empty() {
        return f64::INFINITY;
    }
    let mut rough: Vec<(f64, usize)> = others
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let mut m = f64::INFINITY;
            for oo in 0..MAX_TRIM {
                m = m.min(mean_abs_diff(&o.col(oo)[ROWS], &fixed.col(col)[ROWS]));
            }
            (m, i)
        })
        .collect();
    rough.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut best = f64::INFINITY;
    for &(_, i) in rough.iter().take(REFINE) {
        let (o, fc) = (others[i], fixed.col(col));
        for oo in 0..MAX_TRIM {
            let oc = o.col(oo);
            for k in 0..=2 * SHIFT {
                let d = if fixed_is_left {
                    mean_abs_diff(&oc[k..k + N], &fc[ROWS])
                } else {
                    mean_abs_diff(&oc[ROWS], &fc[k..k + N])
                };
                best = best.min(d);
            }
        }
    }
    best
}

/// Final decision for a seam that passed `score_features`.
///
/// `pool_left` / `pool_right`: smoothed left-edge and right-edge bands of every
/// OTHER portrait page.
pub fn apply_distinctiveness(
    sc: &mut SeamScore,
    lf: &EdgeFeatures,
    rf: &EdgeFeatures,
    pool_left: &[&Band],
    pool_right: &[&Band],
    params: &DetectionParams,
) {
    if pool_left.len().min(pool_right.len()) < MIN_POOL {
        let ok = sc.seam_ratio <= STRICT_SEAM_RATIO
            && sc.corr >= STRICT_CORR
            && sc.coverage >= STRICT_COVERAGE;
        sc.is_spread = ok;
        sc.reason = if ok {
            "seam lines up (strict check: too few pages to compare against)"
        } else {
            "strict check failed (too few pages to compare against)"
        };
        return;
    }
    let (inner_l, inner_r) = (smooth_band(&lf.right), smooth_band(&rf.left));
    let (a, rc) = (&inner_l.col(sc.trim_left)[ROWS], inner_r.col(sc.trim_right));
    let own = (0..=2 * SHIFT)
        .map(|k| mean_abs_diff(&rc[k..k + N], a))
        .fold(f64::INFINITY, f64::min);
    let alt = best_fit(&inner_l, sc.trim_left, pool_left, true).min(best_fit(
        &inner_r,
        sc.trim_right,
        pool_right,
        false,
    ));
    sc.distinct = if alt > 1e-3 { own / alt } else { f64::INFINITY };
    if sc.distinct <= params.max_distinct {
        sc.reason = "seam lines up and is distinctive";
    } else {
        sc.is_spread = false;
        sc.reason = "edges fit other pages about as well (coincidental match)";
    }
}

/// Volume-wide parity consensus on the spreads in `scores`, keyed by their lower
/// page number. When one parity clearly wins (at least 2 spreads and twice the
/// other), off-parity spreads must pass the strict rule or are demoted; their
/// scores are kept. Returns the winning parity.
pub fn apply_parity_consensus(
    first_pages: &[u64],
    scores: &mut [SeamScore],
    params: &DetectionParams,
) -> Option<u64> {
    let spreads = || {
        first_pages
            .iter()
            .zip(scores.iter())
            .filter(|(_, sc)| sc.is_spread)
    };
    let odd = spreads().filter(|(n, _)| *n % 2 == 1).count();
    let even = spreads().count() - odd;
    let parity = if even >= 2 && even >= 2 * odd {
        0
    } else if odd >= 2 && odd >= 2 * even {
        1
    } else {
        return None;
    };
    for (n, sc) in first_pages.iter().zip(scores.iter_mut()) {
        if !sc.is_spread || n % 2 == parity {
            continue;
        }
        let strict = sc.seam_ratio <= STRICT_SEAM_RATIO
            && sc.corr >= STRICT_CORR
            && sc.coverage >= STRICT_COVERAGE
            && (!sc.distinct.is_finite() || sc.distinct <= params.max_distinct * 0.65);
        if !strict {
            sc.is_spread = false;
            sc.reason = "off-parity spread did not meet strict threshold";
        }
    }
    Some(parity)
}

/// Score two decoded images on their own. Without other pages to compare
/// against this applies the strict rule, so it is more conservative than
/// detection inside a folder.
pub fn score_seam(
    left: &PageImage<'_>,
    right: &PageImage<'_>,
    params: &DetectionParams,
) -> SeamScore {
    let (lf, rf) = (
        crate::features::edge_features(left),
        crate::features::edge_features(right),
    );
    let mut sc = score_features(&lf, &rf, params);
    if sc.is_spread {
        apply_distinctiveness(&mut sc, &lf, &rf, &[], &[], params);
    }
    sc
}
