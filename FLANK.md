# Following a thin edge across a gap

A sheet can curve far enough to move its edge several pixels between the two faces of a gap. A fixed outline then clips the sheet on one side and spills into empty space on the other. Flank estimates where the outline moves and reads the measured CT values at those coordinates.

On **48 previously unseen edge columns** of the 3.24 µm scan, Flank recovered **1,797,999 more** nonzero voxels than the 12/16 rule and made **804,334 fewer** false fills. The largest remaining error cluster was at z = 18,684. That height accounted for 806,856 of the 1,167,371 false fills.

## Inspect the 3C gap

```sh
python crop.py 324 --box 11132 11260 3968 4096 7552 7680 --mode flank --output w011.zarr --view
```

Open `w011.zarr/index.html` and turn on **Include review candidates**. With **Highlight additions** on, the extra strip appears in pink. The Zarr array includes the candidates. To switch back to the default repair or to the published scan in Python, read the support labels.

```python
import numpy as np
import zarr

g = zarr.open_group("w011.zarr", mode="r")
ct, support = g["0"][:], g["labels/support/0"][:]
refined = np.where(support == 3, 0, ct)
published = np.where(support != 0, 0, ct)
```

[Flank](flank.py) follows the native mask on an 8 × 8 × 8 grid aligned to the high-Z end of the scan. When a cut splits a cell, the visible part anchors the edge. For the interior, six complete cells on each side give a median signed distance to the edge and a measure of its motion. The interpolated boundary retreats where both outlines fluctuate. A narrow strip seen in the nearest two complete cells on both sides can extend up to eight cells inward. A longer preview history screens out short-lived outlines.

The default `refined` layer stays in place. Flank adds only label 3, leaving populated tile planes untouched. The [replay](flank_check.py) removes label 3 and checks the result against a separate default reader at every position.

## Three matched columns

[ScrollLab's comparison](https://github.com/asaddewan1/ScrollLab-PHerc1667/blob/f23b9a6188eb030f11bdbe06f047c2d238beee69/matched.py) pairs a hidden but intact slice interval [10880, 11008) with the real 3C gap [11132, 11260). The two edge columns are (31, 59) and (32, 59) in Y, X tile coordinates. The interior column is (31, 22).

| Method | Exact edge voxels out of 1,882,789 | False edge fills | Exact interior voxels out of 2,052,373 | w011 vertices with signal out of 649 |
|---|---:|---:|---:|---:|
| Direct CT window | 1,882,789 | 2,291,219 | 2,052,373 | 648 |
| ScrollLab 12/16 | 1,013,767 | 27,937 | 2,018,748 | 464 |
| Refined | 0 | 0 | 2,052,373 | 82 |
| **Flank** | **1,520,404** | **0** | **2,052,373** | **521** |

The [w011 surface check](flank_surface.py) samples rows 850 through 905 by trilinear interpolation. All contributing corners must lie in the same tile and inside 3C. The real gap has no reference mask, so these numbers measure coverage. [Counts by column](results/flank-surface.csv)

## Hidden intervals

The 12/16 rule accepts an XY position when at least 12 of the nearest 16 slices on **each** side carry signal. The replay hides the entire target interval in the native mask and rejects any masked preview read that overlaps it. The original 16-bit scan remains available to all methods.

Recovery is the fraction of nonzero reference voxels restored exactly. A false fill places a nonzero value at a reference zero. Every proposed value on a nonzero reference matched its intensity. The [score file](results/flank-scores.csv) includes all four methods and the separate `changed` count for intensity errors.

| Panel | Columns | Reference voxels | 12/16 recovery | Flank recovery | 12/16 false fills | Flank false fills |
|---|---:|---:|---:|---:|---:|---:|
| [Wierenga boundaries](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles/blob/main/BOUNDARY.md) | 6 | 23,830,492 | 68.94% | 81.48% | 590,266 | 520,148 |
| Pilot | 16 | 22,724,094 | 33.63% | 42.56% | 25,665 | 17,623 |
| Validation | 48 | 33,787,515 | 54.01% | 57.44% | 6,832,920 | 3,243,686 |
| Confirmation | 48 | 49,432,221 | 47.72% | 51.87% | 2,280,590 | 2,833,870 |
| **Final replication** | **48** | **56,965,204** | **43.29%** | **46.44%** | **1,971,705** | **1,167,371** |

Only the final replication panel was held out through the last design change. The first interpolation rule recovered 20,255,391 voxels with 8,473,279 false fills on validation. Checking a longer history reduced these counts to 17,564,051 and 2,869,169. Restoring narrow strips brought back true signal at the cost of extra fills, most visibly on the confirmation panel.

For each new height, the [sampling plan](results/flank-plan.csv) uses eight angular sectors. Each tile has a 4 × 4 footprint on each visible preview face. Eligible tiles cover 1 to 15 pixels of the largest connected component above intensity 16 on both faces. Within each sector the selection favors combined coverage closest to 16 of 32 pixels, then the outermost tile. Each panel samples a different set of heights in the same scan.

In the final panel, Flank recovered more signal in 30 columns, tied in five and recovered less in 13. At z = 6,400 it recovered 44.55% against 50.75% for 12/16, while reducing false fills from 702,416 to 25,782.

## Reproduce the measurements

Install the [dependencies](requirements.txt) and use fresh output paths. The edge check reads just the two matched edge columns. The full replay covers all 169 positions and needs about 2.2 GiB of local cache. Add `--offline` to reuse a populated cache.

```sh
python flank_check.py edges.csv --panel edge
python flank_check.py scores.csv
python flank_surface.py surface.csv
```

[Scan sources and terms](README.md#data-and-license) · [ScrollLab surface protocol](https://github.com/asaddewan1/ScrollLab-PHerc1667/blob/f23b9a6188eb030f11bdbe06f047c2d238beee69/mesh_overlay.py) · [Control locations](results/flank-plan.csv)
