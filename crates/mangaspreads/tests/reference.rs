//! Compares the Rust port against results produced by tests/reference/spreads.py
//! (regenerate the fixtures with tests/reference/gen_fixtures.py), with its
//! `to_gray_f32` and paper luma switched from BT.601 to BT.709 weights
//! (13933, 46871, 4732, rounded, `>> 16`).
//!
//! The port has since taken post-processor's calibration (0.46.9), so two
//! values legitimately differ from Python: `seam_ratio` on pages shorter than
//! WORK_H (the in-page step is scaled) and `distinct` (the trims are locked).
//! Decisions and reasons must still match.

mod common;

use common::*;
use mangaspreads::*;
use serde_json::Value;

pub fn fixture(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn close(a: f64, b: Option<f64>, tol: f64, what: &str) {
    match b {
        None => assert!(!a.is_finite(), "{what}: expected non-finite, got {a}"),
        Some(b) => assert!(
            (a - b).abs() <= tol * (1.0 + b.abs()),
            "{what}: rust {a} vs python {b}"
        ),
    }
}

fn ints(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as f32)
        .collect()
}

fn channels(ch: u64) -> Channels {
    match ch {
        1 => Channels::Gray,
        3 => Channels::Rgb,
        _ => Channels::Rgba,
    }
}

#[test]
fn edge_features_match_python_exactly() {
    for case in fixture("features.json").as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (w, h, ch) = (
            case["w"].as_u64().unwrap() as usize,
            case["h"].as_u64().unwrap() as usize,
            case["ch"].as_u64().unwrap() as usize,
        );
        let px = scene(case["seed"].as_u64().unwrap(), w, h, ch);
        let img = PageImage::new(w as u32, h as u32, channels(ch as u64), &px).unwrap();
        let f = edge_features(&img);
        assert_eq!((f.width as usize, f.height as usize), (w, h));
        for (side, band) in [("left", &f.left), ("right", &f.right)] {
            let want = ints(&case[side]);
            for c in 0..EDGE_BAND {
                let got = band.col(c);
                let exp = &want[c * WORK_H..(c + 1) * WORK_H];
                let bad = got.iter().zip(exp).filter(|(a, b)| a != b).count();
                assert_eq!(bad, 0, "{name} {side} col {c}: {bad} differing rows");
            }
        }
        close(
            f.paper,
            case["paper"].as_f64(),
            1e-4,
            &format!("{name} paper"),
        );
    }
}

/// `low_res`: the pages are shorter than WORK_H, so `seam_ratio` uses the scaled step.
fn check_score(sc: &SeamScore, want: &Value, low_res: bool, what: &str) {
    assert_eq!(
        sc.is_spread,
        want["is_spread"].as_bool().unwrap(),
        "{what} is_spread"
    );
    assert_eq!(sc.reason, want["reason"].as_str().unwrap(), "{what} reason");
    assert_eq!(
        sc.segments as u64,
        want["segments"].as_u64().unwrap(),
        "{what} segments"
    );
    if !low_res {
        close(
            sc.seam_ratio,
            want["seam_ratio"].as_f64(),
            1e-4,
            &format!("{what} seam_ratio"),
        );
    }
    close(
        sc.corr,
        want["corr"].as_f64(),
        1e-4,
        &format!("{what} corr"),
    );
    close(
        sc.coverage,
        want["coverage"].as_f64(),
        1e-6,
        &format!("{what} coverage"),
    );
    close(sc.mad, want["mad"].as_f64(), 1e-4, &format!("{what} mad"));
    // locked trims move `distinct`, so only whether it was computed must agree
    assert_eq!(
        sc.distinct.is_finite(),
        want["distinct"].as_f64().is_some(),
        "{what} distinct {}",
        sc.distinct
    );
}

fn build_folder(cfg: &Value) -> Vec<(u64, Vec<u8>, u32, u32, Channels)> {
    let g = |k: &str| cfg[k].as_u64().unwrap();
    let (pw, h, ch, base) = (
        g("pw") as usize,
        g("h") as usize,
        g("ch") as usize,
        g("base"),
    );
    let mut pages: Vec<(u64, Vec<u8>)> = (1..=g("pages"))
        .map(|n| (n, scene(base + n, pw, h, ch)))
        .collect();
    for a in cfg["spreads"].as_array().unwrap() {
        let a = a.as_u64().unwrap();
        let wide = scene(base + 5000 + a, 2 * pw, h, ch);
        let (mut l, mut r) = halves(&wide, 2 * pw, h, ch);
        if cfg["rtl"].as_bool().unwrap() {
            std::mem::swap(&mut l, &mut r);
        }
        pages[a as usize - 1].1 = l;
        pages[a as usize].1 = r;
    }
    pages
        .into_iter()
        .map(|(n, px)| (n, px, pw as u32, h as u32, channels(ch as u64)))
        .collect()
}

#[test]
fn pair_scores_match_python() {
    for cfg in fixture("folders.json").as_array().unwrap() {
        let fname = cfg["name"].as_str().unwrap();
        let pages = build_folder(cfg);
        let feats: Vec<EdgeFeatures> = pages
            .iter()
            .map(|(_, px, w, h, c)| edge_features(&PageImage::new(*w, *h, *c, px).unwrap()))
            .collect();
        let rtl = cfg["detect_rtl"].as_bool().unwrap();
        let params = DetectionParams::default();
        let sm: Vec<(Band, Band)> = feats
            .iter()
            .map(|f| (smooth_band(&f.left), smooth_band(&f.right)))
            .collect();
        for want in cfg["pair_scores"].as_array().unwrap() {
            let a = want["a"].as_u64().unwrap() as usize - 1;
            let (ln, rn) = if rtl { (a + 1, a) } else { (a, a + 1) };
            let mut sc = score_features(&feats[ln], &feats[rn], &params);
            if sc.is_spread {
                let pl: Vec<&Band> = (0..feats.len())
                    .filter(|&i| i != ln && i != rn)
                    .map(|i| &sm[i].0)
                    .collect();
                let pr: Vec<&Band> = (0..feats.len())
                    .filter(|&i| i != ln && i != rn)
                    .map(|i| &sm[i].1)
                    .collect();
                apply_distinctiveness(&mut sc, &feats[ln], &feats[rn], &pl, &pr, &params);
            }
            let low_res = (cfg["h"].as_u64().unwrap() as usize) < WORK_H;
            check_score(&sc, want, low_res, &format!("{fname} pair {}", a + 1));
        }
    }
}

#[test]
fn detect_spreads_matches_python() {
    for cfg in fixture("folders.json").as_array().unwrap() {
        let fname = cfg["name"].as_str().unwrap();
        let pages = build_folder(cfg);
        let imgs: Vec<PageInput> = pages
            .iter()
            .map(|(n, px, w, h, c)| PageInput {
                number: *n,
                image: PageImage::new(*w, *h, *c, px).unwrap(),
            })
            .collect();
        for run in cfg["runs"].as_array().unwrap() {
            let variant = run["variant"].as_str().unwrap();
            let opts = DetectOptions {
                rtl: run["rtl"].as_bool().unwrap(),
                pairs: run["pairs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| (p[0].as_u64().unwrap(), p[1].as_u64().unwrap()))
                    .collect(),
                detect: run["detect"].as_bool().unwrap(),
                threads: Some(2),
                params: DetectionParams {
                    max_distinct: run["max_distinct"].as_f64().unwrap(),
                    min_segments: run["min_segments"].as_u64().unwrap() as usize,
                    ..Default::default()
                },
            };
            let got = detect_spreads(&imgs, &opts).unwrap();
            let want = run["results"].as_array().unwrap();
            let what = format!("{fname}/{variant}");
            assert_eq!(
                got.len(),
                want.len(),
                "{what}: {:?}",
                got.iter().map(|r| r.first).collect::<Vec<_>>()
            );
            for (g, w) in got.iter().zip(want) {
                assert_eq!(g.first, w["first"].as_u64().unwrap(), "{what}");
                assert_eq!(g.second, w["second"].as_u64().unwrap(), "{what}");
                assert_eq!(g.left, w["left"].as_u64().unwrap(), "{what} left");
                assert_eq!(g.right, w["right"].as_u64().unwrap(), "{what} right");
                assert_eq!(g.forced, w["forced"].as_bool().unwrap(), "{what} forced");
                match (&g.score, w["score"].is_null()) {
                    (None, true) => {}
                    (Some(sc), false) => {
                        let low_res = (cfg["h"].as_u64().unwrap() as usize) < WORK_H;
                        check_score(sc, &w["score"], low_res, &format!("{what} {}", g.first))
                    }
                    _ => panic!("{what}: score presence differs"),
                }
            }
        }
    }
}

fn gimg(p: &[u8], w: u32, h: u32) -> PageImage<'_> {
    PageImage::new(w, h, Channels::Gray, p).unwrap()
}

fn gray_page(seed: u64, w: usize, h: usize) -> Vec<u8> {
    scene(seed, w, h, 1)
}

#[test]
fn rejects_bad_buffers() {
    assert!(PageImage::new(0, 10, Channels::Gray, &[]).is_err());
    assert!(PageImage::new(2, 2, Channels::Rgb, &[0; 11]).is_err());
    assert!(PageImage::new(2, 2, Channels::Rgb, &[0; 12]).is_ok());
}

#[test]
fn non_consecutive_pair_is_an_error() {
    let opts = DetectOptions {
        pairs: vec![(3, 5)],
        ..Default::default()
    };
    assert_eq!(
        detect_spreads(&[], &opts).unwrap_err(),
        Error::NotConsecutive(3, 5)
    );
}

fn pages_of<'a>(numbers: &[u64], px: &'a [u8], w: u32, h: u32) -> Vec<PageInput<'a>> {
    numbers
        .iter()
        .map(|&number| PageInput {
            number,
            image: gimg(px, w, h),
        })
        .collect()
}

#[test]
fn pair_order_is_normalised_and_missing_pairs_ignored() {
    let px = gray_page(1, 100, 150);
    let imgs = pages_of(&[1, 2], &px, 100, 150);
    let opts = DetectOptions {
        pairs: vec![(2, 1), (8, 9)],
        detect: false,
        ..Default::default()
    };
    let r = detect_spreads(&imgs, &opts).unwrap();
    assert_eq!(r.len(), 1);
    assert!(r[0].forced && r[0].score.is_none());
    assert_eq!(
        (r[0].first, r[0].second, r[0].left, r[0].right),
        (1, 2, 1, 2)
    );
}

#[test]
fn rtl_swaps_left_and_right() {
    let px = gray_page(1, 100, 150);
    let imgs = pages_of(&[1, 2], &px, 100, 150);
    let opts = DetectOptions {
        rtl: true,
        pairs: vec![(1, 2)],
        detect: false,
        ..Default::default()
    };
    let r = detect_spreads(&imgs, &opts).unwrap();
    assert_eq!((r[0].left, r[0].right), (2, 1));
}

#[test]
fn duplicate_page_numbers_are_an_error() {
    let px = gray_page(1, 100, 150);
    let imgs = pages_of(&[4, 4], &px, 100, 150);
    assert_eq!(
        detect_spreads(&imgs, &DetectOptions::default()).unwrap_err(),
        Error::DuplicatePage(4)
    );
}

#[test]
fn landscape_and_height_mismatch_are_rejected() {
    let params = DetectionParams::default();
    let wide = gray_page(1, 1500, 1000);
    let page = gray_page(2, 500, 1000);
    let tall = gray_page(3, 500, 1100);
    let sc = score_seam(&gimg(&wide, 1500, 1000), &gimg(&page, 500, 1000), &params);
    assert!(!sc.is_spread && sc.reason == "already landscape");
    let sc = score_seam(&gimg(&page, 500, 1000), &gimg(&tall, 500, 1100), &params);
    assert!(!sc.is_spread && sc.reason == "heights differ");
}

#[test]
fn blank_pages_are_not_spreads() {
    let blank = vec![255u8; 500 * 1000];
    let img = gimg(&blank, 500, 1000);
    let sc = score_seam(&img, &img, &DetectionParams::default());
    assert!(!sc.is_spread);
    assert_eq!(sc.reason, "inner edge mostly blank");
}

#[test]
fn score_seam_joins_a_real_spread_and_rejects_unrelated_pages() {
    let (w, h) = (600usize, 1500usize);
    let wide = scene(77, 2 * w, h, 1);
    let (l, r) = halves(&wide, 2 * w, h, 1);
    let other = scene(78, w, h, 1);
    let img = |p| gimg(p, w as u32, h as u32);
    let p = DetectionParams::default();
    let hit = score_seam(&img(&l), &img(&r), &p);
    assert!(hit.is_spread, "{}", hit.reason);
    assert!(hit.seam_ratio < 1.0 && hit.corr > 0.9);
    assert!(!score_seam(&img(&l), &img(&other), &p).is_spread);
}

#[test]
fn unreadable_features_are_skipped_not_fatal() {
    let entries = vec![
        PageFeatures {
            number: 1,
            features: None,
        },
        PageFeatures {
            number: 2,
            features: None,
        },
    ];
    assert!(
        detect_from_features(&entries, &DetectOptions::default())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn single_and_multi_thread_agree() {
    let px: Vec<Vec<u8>> = (0..4).map(|i| scene(40 + i, 200, 300, 3)).collect();
    let imgs: Vec<PageInput> = px
        .iter()
        .enumerate()
        .map(|(i, p)| PageInput {
            number: i as u64 + 1,
            image: PageImage::new(200, 300, Channels::Rgb, p).unwrap(),
        })
        .collect();
    let a = compute_features(&imgs, Some(1));
    let b = compute_features(&imgs, Some(4));
    for (x, y) in a.iter().zip(&b) {
        let (x, y) = (x.features.as_ref().unwrap(), y.features.as_ref().unwrap());
        assert_eq!((&x.left, &x.right, x.paper), (&y.left, &y.right, y.paper));
    }
}
