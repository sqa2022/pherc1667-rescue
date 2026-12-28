# Recovering the edge inside a preview cell

The outline of a roll can move through a missing interval. At one edge a 32³ cell can contain both the last sheet and air. The reader can now accept a 16³ part of that cell and leave the rest blank. Every restored byte still comes from the native donor at its original position. The [decision rule](contour.py) uses the existing trees.

* Use `refined` (default) for export. Deep inside a long fine-scan gap it withdraws some border additions.
* Use `corners` to inspect a wider part of the middle of that gap. Both methods use the same local test near the ends.
* Use [`coherent`](RIM.md) to select border voxels from neighbouring 32-voxel cells. All three retain the original interior.

## How far into a real gap can we follow a sheet?

We followed [Wierenga's six registered traces](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles/blob/main/evidence/profiles.md). A profile needs signal in each of nine 8 × 8 neighbourhoods. The fraction of profiles meeting this criterion gives usable coverage in the gap.

| Complete profiles | Requested | Bands interior | Wierenga Combined | Coherent | Refined |
|---|---:|---:|---:|---:|---:|
| Axial | 35,149 | 31,608 | 32,638 | 32,722 | **32,764** |
| Normal to paper | 35,149 | 31,586 | 32,620 | 32,777 | **33,022** |

On matched intact rows, Refined and Combined recover all 35,149 profiles in both directions. On the nine-row 3B strip at columns [6178,6370), Refined gives 1,567 axial and 1,560 normal profiles. Combined gives 1,514 in both directions. Requiring nine distinct addresses leaves 928 normal profiles against 902. [Traces](results/edge-lines.csv) · [Nine rows](results/edge-rib.csv) · [Control](results/edge-control.csv)

## Matched native tests

A correct fill equals a withheld nonzero byte. A wrong fill is any proposed positive byte differing from the reference, including a positive byte inserted into air. The same hidden regions can be used to compare methods. Tuning used these regions, so the results are retrospective. We read the published scores for Combined and replayed the other columns locally.

| Reference panel | Nonzero truth | Bands interior | Wide | Combined | Refined | Corners |
|---|---:|---:|---:|---:|---:|---:|
| [40 patches](https://github.com/ckchmod/pherc1667-bands/blob/main/results/second.csv) | 4,543,570 | 4,304,896 | 4,496,016 | — | 4,479,414 | 4,521,465 |
| [110 columns](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles/blob/main/evidence/overlay.json) | 445,293,305 | 186,210,115 | 231,728,957 | 212,580,650 | 268,467,235 | 276,935,722 |
| [Eight more](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles/blob/main/FRESH.md) | 40,672,461 | 16,331,994 | 40,542,996 | 36,983,963 | 39,834,334 | 40,672,461 |
| [Six at the edge](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles/blob/main/evidence/boundary.json) | 23,830,492 | 0 | 4,485,642 | 3,363,255 | 6,533,523 | 6,533,523 |

Wide made 521,630 wrong additions in the 110-column panel. Every other displayed cell had zero. The six boundary columns include three where an unrestricted donor would add 4,957,685 wrong values. Refined reaches 107,434 correct values in the inner column starting at Z 12796 and abstains on the other two. Across all six, it recovers 215,552 complete axial profiles (111,616 Combined) with zero false completions. The [replay](boundary.py) checks every column's positive count and unrestricted donor errors against the published results. Some heights in this six-column panel overlap the training volume.

[All 238 development cases](results/edge-native.csv) · [Boundary counts](results/edge-boundary.csv) · [96 short sites](results/edge-96.csv) · [160 short sites](results/edge-160.csv)

## Check the risky parts separately

Each site has nine full-resolution 128 × 128 planes. Selection excludes XY tiles used by previous panels. Sites from one scan remain correlated. The two development panels exposed mistakes around the middle of long gaps. We fixed the central clearance test before the repeat. The repeat uses the same six heights with a new seed and new XY tiles. The later near-flank change cannot affect its central planes.

| Exact / wrong | Sites | Nonzero truth | Wide | Coherent | Corners | Refined |
|---|---:|---:|---:|---:|---:|---:|
| [Eight slabs](results/edge-240.csv) | 240 | 29,585,508 | 11,447,905 / 8,778 | 14,413,466 / 11,648 | 15,846,835 / 11,648 | 15,203,569 / 0 |
| [Long gaps, middle](results/edge-long.csv) | 240 | 31,158,970 | 12,121,377 / 40,355 | 13,346,398 / 39,394 | 14,148,194 / 39,394 | 7,001,223 / 0 |
| [Repeat, middle](results/edge-repeat.csv) | 120 | 15,068,653 | 6,135,278 / 8,896 | 6,814,118 / 0 | 7,111,483 / 0 | 3,240,879 / 0 |

The central clearance test costs nearly half the recoverable signal on this repeat. For a closer look at a blank area, compare the two exports at the same coordinates.

For the [near-flank test](near_test.py) we selected ten new XY tiles per slab where the extra rule proposed the most new half cells. We fixed the full list before reading their native planes. Across [120 targeted sites](results/edge-near.csv) the original selection produced 4,488,197 correct and 3,455 wrong fills. The added cells produced **4,990,571 more correct fills and no further errors**. All 3,455 mistakes were in one tile at Z 18840. This intentionally selects large changes.

A [whole-slab diagnostic](results/edge-preview.csv) flags a preview cell as touched even if only one octant was accepted. Across 34 control slabs, Refined touches 204 masked-empty cells with positive donor averages (two coarse, 202 fine). Wide touches 701, the interior zero. Downsampling and partial support make this an alert for review. Only the native tests count exact byte errors.

## Decision and replay

Test each corner against the eight incident preview cells. The largest clipped tree score there must be below −3, and below −2 throughout the parent cell's 3 × 3 × 3 neighbourhood. On the fine scan require the two signed boundary distances to differ by over eight cells, or a parent score below −6 within the first five layers from either end. A whole neighbourhood below −5 also qualifies. In Refined, starting at the sixth layer from either end of a fine gap, rim additions must have shared XY clearance greater than the zero-based depth from the nearer end. Preview cells stay aligned to the global origin even when a missing band begins inside a cell.

```sh
python -m unittest discover
python examples.py five --cache cache --view
python verify.py native.csv --cache cache
python new_panel.py sites96.csv --cache cache
python rim_test.py sites160.csv --cache cache
python rim_test.py sites240.csv --panel fresh --cache cache
python rim_test.py middle.csv --panel long --cache cache
python rim_test.py repeat.csv --panel repeat --cache cache
python near_test.py near.csv --cache cache
python preview_test.py preview.csv --cache cache
python boundary.py six.csv --cache cache
python traces.py lines --cache cache --profiles
python ribbon.py strip --cache cache
python ribbon.py control --cache cache --control
```

Use a fresh output path per command. The native replay fetches large CT blocks. The short panels use byte ranges. Add `--offline` to work only from an existing cache. Keep scan data and generated surfaces local under the [source terms](README.md#data-and-license).
