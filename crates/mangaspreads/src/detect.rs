use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::features::{Band, EdgeFeatures, edge_features};
use crate::image::{Error, PageImage};
use crate::score::{
    DetectionParams, SeamScore, apply_distinctiveness, apply_parity_consensus, score_features,
    smooth_band,
};

/// A decoded page and the number it has in the book.
#[derive(Clone, Copy, Debug)]
pub struct PageInput<'a> {
    pub number: u64,
    pub image: PageImage<'a>,
}

/// A page whose edge features are already computed (`None` = unreadable).
#[derive(Clone, Debug)]
pub struct PageFeatures {
    pub number: u64,
    pub features: Option<EdgeFeatures>,
}

#[derive(Clone, Debug)]
pub struct DetectOptions {
    pub rtl: bool,
    /// Pairs of consecutive page numbers to report without checking them.
    pub pairs: Vec<(u64, u64)>,
    /// Look for spreads beyond `pairs`.
    pub detect: bool,
    /// Feature-extraction threads; `None` = all cores.
    pub threads: Option<usize>,
    pub params: DetectionParams,
}

impl Default for DetectOptions {
    fn default() -> Self {
        Self {
            rtl: false,
            pairs: Vec::new(),
            detect: true,
            threads: None,
            params: DetectionParams::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpreadResult {
    /// Lower page number.
    pub first: u64,
    /// Higher page number.
    pub second: u64,
    /// Page number of the left half (`first` unless right-to-left).
    pub left: u64,
    /// Page number of the right half.
    pub right: u64,
    /// Came from `pairs` rather than detection.
    pub forced: bool,
    /// `None` for forced pairs.
    pub score: Option<SeamScore>,
}

/// Compute edge features for every page, in parallel; results keep the input order.
pub fn compute_features(pages: &[PageInput<'_>], threads: Option<usize>) -> Vec<PageFeatures> {
    let n = threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
        .clamp(1, pages.len().max(1));
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<EdgeFeatures>>> = Mutex::new(vec![None; pages.len()]);
    std::thread::scope(|s| {
        for _ in 0..n {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(p) = pages.get(i) else { break };
                    let f = edge_features(&p.image);
                    out.lock().unwrap()[i] = Some(f);
                }
            });
        }
    });
    pages
        .iter()
        .zip(out.into_inner().unwrap())
        .map(|(p, features)| PageFeatures {
            number: p.number,
            features,
        })
        .collect()
}

/// Find spreads among decoded pages; nothing is joined or written.
pub fn detect_spreads(
    pages: &[PageInput<'_>],
    opts: &DetectOptions,
) -> Result<Vec<SpreadResult>, Error> {
    check_unique(pages.iter().map(|p| p.number))?;
    detect_from_features(&compute_features(pages, opts.threads), opts)
}

fn check_unique(numbers: impl Iterator<Item = u64>) -> Result<(), Error> {
    let mut seen = BTreeSet::new();
    for n in numbers {
        if !seen.insert(n) {
            return Err(Error::DuplicatePage(n));
        }
    }
    Ok(())
}

/// Same as `detect_spreads`, for callers that computed (and dropped the pixels
/// of) each page's features themselves with `edge_features`.
pub fn detect_from_features(
    entries: &[PageFeatures],
    opts: &DetectOptions,
) -> Result<Vec<SpreadResult>, Error> {
    check_unique(entries.iter().map(|e| e.number))?;
    let pages: BTreeMap<u64, Option<&EdgeFeatures>> = entries
        .iter()
        .map(|e| (e.number, e.features.as_ref()))
        .collect();
    let ordered = |a: u64, b: u64| if opts.rtl { (b, a) } else { (a, b) };

    let mut forced: BTreeSet<(u64, u64)> = BTreeSet::new();
    for &(x, y) in &opts.pairs {
        let (a, b) = (x.min(y), x.max(y));
        if a.checked_add(1) != Some(b) {
            return Err(Error::NotConsecutive(a, b));
        }
        if pages.contains_key(&a) && pages.contains_key(&b) {
            forced.insert((a, b));
        }
    }
    let forced_pages: BTreeSet<u64> = forced.iter().flat_map(|&(a, b)| [a, b]).collect();
    let feat = |n: u64| pages.get(&n).copied().flatten();

    type Candidate = (f64, u64, u64, Option<SeamScore>);
    let mut candidates: Vec<Candidate> = forced.iter().map(|&(a, b)| (-1.0, a, b, None)).collect();

    if opts.detect {
        let usable: Vec<u64> = pages
            .keys()
            .copied()
            .filter(|&n| feat(n).is_some())
            .collect();
        let portrait: Vec<u64> = usable
            .iter()
            .copied()
            .filter(|&n| feat(n).unwrap().portrait())
            .collect();
        let smoothed: Vec<(Band, Band)> = portrait
            .iter()
            .map(|&n| {
                let f = feat(n).unwrap();
                (smooth_band(&f.left), smooth_band(&f.right))
            })
            .collect();
        let index: HashMap<u64, usize> =
            portrait.iter().enumerate().map(|(i, &n)| (n, i)).collect();
        let (mut firsts, mut scores) = (Vec::new(), Vec::new());

        for &a in &usable {
            let Some(b) = a.checked_add(1) else { continue };
            if feat(b).is_none() || forced_pages.contains(&a) || forced_pages.contains(&b) {
                continue;
            }
            let (ln, rn) = ordered(a, b);
            let (lf, rf) = (feat(ln).unwrap(), feat(rn).unwrap());
            let mut sc = score_features(lf, rf, &opts.params);
            if sc.is_spread && !portrait.is_empty() {
                let skip = |i: &usize| !(index.get(&ln) == Some(i) || index.get(&rn) == Some(i));
                let pool_l: Vec<&Band> = (0..portrait.len())
                    .filter(skip)
                    .map(|i| &smoothed[i].0)
                    .collect();
                let pool_r: Vec<&Band> = (0..portrait.len())
                    .filter(skip)
                    .map(|i| &smoothed[i].1)
                    .collect();
                apply_distinctiveness(&mut sc, lf, rf, &pool_l, &pool_r, &opts.params);
            }
            if sc.is_spread {
                firsts.push(a);
                scores.push(sc);
            }
        }
        apply_parity_consensus(&firsts, &mut scores, &opts.params);
        for (a, sc) in firsts.into_iter().zip(scores) {
            if sc.is_spread {
                let key = if sc.distinct.is_nan() {
                    sc.seam_ratio
                } else {
                    sc.distinct
                };
                candidates.push((key, a, a + 1, Some(sc)));
            }
        }
    }

    candidates.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    let mut used: BTreeSet<u64> = BTreeSet::new();
    let mut results = Vec::new();
    for (_, a, b, sc) in candidates {
        if used.contains(&a) || used.contains(&b) {
            continue;
        }
        used.extend([a, b]);
        let (left, right) = ordered(a, b);
        results.push(SpreadResult {
            first: a,
            second: b,
            left,
            right,
            forced: sc.is_none(),
            score: sc,
        });
    }
    results.sort_by_key(|r| r.first);
    Ok(results)
}
