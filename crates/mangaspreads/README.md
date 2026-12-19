# mangaspreads

Find two-page spreads that were scanned as two separate pages.

Give it decoded pages and their page numbers. It tells you which consecutive
pairs continue across the seam. Nothing is joined, moved or written, and it
never opens files: reading images and naming pages is up to you.

## use

Pages are a dict of page number to a `uint8` array shaped `(H, W)` or
`(H, W, C)` with 1, 3 or 4 channels.

```python
# TODO: Replace with the new one
# import numpy as np
# from PIL import Image
# import mangaspreads

# pages = {n: np.asarray(Image.open(f"{n:03d}.png")) for n in range(1, 41)}

# for spread in mangaspreads.detect_spreads(pages, rtl=True):
#     print(spread.first, spread.second, spread.score.reason)
```

Each result has `first`, `second`, `left`, `right`, `forced` and `score`.

| option | default | description |
| --- | --- | --- |
| `rtl` | `False` | Right-to-left book: page `n + 1` is the left half. |
| `pairs` | `()` | Pairs to report without checking, like `[(12, 13)]`. |
| `detect` | `True` | Set `False` to report only `pairs`. |
| `threads` | all cores | Threads used to read the pages. |
| `params` | defaults | A `DetectionParams`, see below. |

Other functions: `compute_features` and `detect_from_features` keep only a few
edge columns per page instead of the whole image, `edge_features` does one
page, and `score_seam(left, right)` scores a single pair.

### thresholds

```python
params = mangaspreads.DetectionParams(max_distinct=0.5)
```

| option | default | description |
| --- | --- | --- |
| `max_distinct` | `0.7` | Seam must fit under this fraction of the best fit with any other page. |
| `max_seam_ratio` | `2.5` | Largest seam difference compared with the difference inside a page. |
| `min_coverage` | `0.05` | Share of the emptier edge that must be artwork. |
| `min_segments` | `3` | Pieces of the edge that must have detail on both sides. |
| `height_tol` | `0.02` | How far apart two page heights may be. |
| `min_macro_std` | `6.0` | How much the smoothed seam must vary (rejects flat or screentone margins). |
| `min_corr` | `0.25` | Median correlation the seam detail needs; densely hatched seams are exempt. |

Seams along a straight panel frame are always rejected. When most spreads in a
book start on one page parity, spreads on the other parity must pass the strict
rule.

With fewer than 16 other pages to compare against, a stricter fixed rule is
used. Bad input raises `ValueError` or `TypeError`.
