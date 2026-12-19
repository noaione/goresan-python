//! The checks ported from post-processor 0.46.9 (`crates/core/src/spreads.rs`).

use mangaspreads::*;

fn features(page: &[u8], w: usize, h: usize) -> EdgeFeatures {
    edge_features(&PageImage::new(w as u32, h as u32, Channels::Gray, page).unwrap())
}

#[test]
fn rejects_halftone_margin_and_framed_panel_borders() {
    let (w, h) = (400usize, WORK_H);
    let params = DetectionParams::default();

    // a periodic screentone margin, with white paper inside so `paper == 255`
    let mut page = vec![255u8; w * h];
    for y in 0..h {
        for x in 0..w {
            page[y * w + x] = if x < 36 || x >= w - 36 {
                if x % 3 == 0 && y % 3 == 0 { 120 } else { 225 }
            } else if y % 40 < 20 {
                180
            } else {
                255
            };
        }
    }
    let f = features(&page, w, h);
    let sc = score_features(&f, &f, &params);
    assert!(!sc.is_spread, "{sc:?}");
    assert!(
        sc.reason.contains("macro vertical variation"),
        "{}",
        sc.reason
    );

    // a vertical gradient with a crisp 3 px black frame 18 px in from both edges
    let mut framed = vec![0u8; w * h];
    for y in 0..h {
        let grad = (160.0 + 70.0 * (y as f64 / h as f64)) as u8;
        framed[y * w..(y + 1) * w].fill(grad);
        for dx in 18..21 {
            framed[y * w + dx] = 15;
            framed[y * w + w - 1 - dx] = 15;
        }
    }
    let f = features(&framed, w, h);
    assert!(f.left_has_panel_border && f.right_has_panel_border);
    assert_eq!(
        score_features(&f, &f, &params).reason,
        "panel border near inner edge"
    );

    // a black margin around a white panel inset 20 px
    let mut dark = vec![15u8; w * h];
    for y in 0..h {
        dark[y * w + 20..y * w + w - 20].fill(240);
    }
    let f = features(&dark, w, h);
    assert!(f.left_has_panel_border && f.right_has_panel_border);
    assert_eq!(
        score_features(&f, &f, &params).reason,
        "panel border near inner edge"
    );
}

#[test]
fn distinctiveness_locks_trims_against_blank_pages() {
    let (w, h) = (400usize, WORK_H);
    let mut left = vec![255u8; w * h];
    let mut right = vec![255u8; w * h];
    for y in 0..h {
        let v = (40.0 + 90.0 * (y as f64 / 73.0).sin().abs() + 70.0 * (y as f64 / 19.0).cos().abs())
            .clamp(20.0, 230.0) as u8;
        left[y * w..(y + 1) * w].fill(v);
        right[y * w..(y + 1) * w].fill(v);
        // a 1 px white gutter sliver on the right page's inner edge
        right[y * w] = 255;
    }
    let blank = features(&vec![255u8; w * h], w, h);
    let mut entries = vec![
        PageFeatures {
            number: 1,
            features: Some(features(&left, w, h)),
        },
        PageFeatures {
            number: 2,
            features: Some(features(&right, w, h)),
        },
    ];
    entries.extend((3..23).map(|number| PageFeatures {
        number,
        features: Some(blank.clone()),
    }));
    let got = detect_from_features(&entries, &DetectOptions::default()).unwrap();
    assert_eq!(
        got.iter().map(|r| (r.first, r.second)).collect::<Vec<_>>(),
        [(1, 2)],
        "{:?}",
        got.first().and_then(|r| r.score.clone())
    );
}

#[test]
fn upscaled_low_res_spread_keeps_its_seam_ratio() {
    let (w, h) = (400usize, 600usize);
    let mut left = vec![255u8; w * h];
    let mut right = vec![255u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let gx = if x < w / 2 { x } else { w - 1 - x };
            let wave = (y as f64 / 23.0).sin() * 60.0
                + (y as f64 / 7.0).cos() * 35.0
                + (gx as f64 * 1.5).sin() * 30.0;
            let v = (130.0 + wave).clamp(20.0, 235.0) as u8;
            left[y * w + x] = v;
            right[y * w + (w - 1 - x)] = v;
        }
    }
    let sc = score_features(
        &features(&left, w, h),
        &features(&right, w, h),
        &DetectionParams::default(),
    );
    assert!(sc.is_spread, "{sc:?}");
}

#[test]
fn parity_consensus_demotes_a_weak_off_parity_spread() {
    let mk = |seam_ratio: f64, corr: f64, distinct: f64| SeamScore {
        is_spread: true,
        reason: "seam lines up and is distinctive",
        seam_ratio,
        corr,
        coverage: 0.5,
        segments: 10,
        distinct,
        mad: 10.0,
        trim_left: 0,
        trim_right: 0,
    };
    let mut scores = [
        mk(0.9, 0.7, 0.2),
        mk(0.8, 0.8, 0.1),
        mk(1.0, 0.65, 0.25),
        mk(2.2, 0.35, 0.60),
    ];
    let parity = apply_parity_consensus(&[2, 6, 8, 11], &mut scores, &DetectionParams::default());
    assert_eq!(parity, Some(0));
    assert!(scores[..3].iter().all(|s| s.is_spread));
    assert!(!scores[3].is_spread);
    assert!(scores[3].reason.contains("off-parity"));
}
