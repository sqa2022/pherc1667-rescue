# Recovering a receding edge

A missing mask often crosses a real hollow in the papyrus. A confident decision in one 32-voxel cell can put CT into the hollow. The `coherent` rule preceding [Refined](CORNERS.md) looks at neighbouring cells before admitting a border voxel. It preserves the [Bands](https://github.com/ckchmod/pherc1667-bands) interior. No missing intensity is synthesized.

At 7.91 µm the rule withdraws a shallow extension next to a positive risk score in the same plane. A quiet 3 × 3 × 3 neighbourhood with low mean risk permits a small extra extension. At 3.24 µm the neighbourhood criterion applies where the two surviving boundaries differ by over eight preview cells. The fitted trees are unchanged. [Implementation](contour.py) · [Original decision rules](EDGE.md).

## Four reserved intervals

The decision rule was fixed before fetching the nine native planes for each of **160** new locations. There are two intervals per scan, with 40 sites per interval. The sampler uses only surviving outlines to select XY positions at different distances from the edge. It excludes previous panel columns and checks the heights against the fitting windows. These are correlated regions from two scans of one scroll.

| Method | Exact additions | Wrong additions |
|---|---:|---:|
| Core | 4,161,516 | 0 |
| Wide | 8,110,059 | 6,325 |
| Guarded | 10,799,610 | 0 |
| **Coherent** | **11,254,108** | **0** |
| Reach, for inspection | 17,676,780 | 120,070 |

The withheld archive has **20,768,995** nonzero bytes. A wrong addition is any proposed nonzero value differing from the reference, including a fill into a masked zero. Coherent gained over guarded at 20 sites, tied at 138 and lost at two. Against wide the counts were 71, 81 and eight. It never lost to core on this panel. [All 800 measurements](results/rim-reserved.csv) · [Sampling](rim_test.py).

The earlier panels now serve as development checks. On the [96 nine-plane sites](results/rim-replay.csv), coherent recovered 8,012,741 bytes with zero wrong additions. Guarded had 7,806,830 correct and 519 wrong. Across the [238 longer controls](results/rim-native.csv) the exact totals were 576,157,280 and 561,719,684 respectively, both with zero wrong additions.

## Six traces through real gaps

A complete profile has local 8 × 8 signal support at each of its nine sample slots. A dark measurement can still be valid. The real gaps lack reference masks, so these counts measure coverage. We follow [Nicholas Wierenga’s protocol](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles/blob/main/PROFILES.md). The Combined column uses the [author's published results](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles/blob/main/evidence/profiles.md).

| Direction | Requested | Guarded | Combined | Coherent |
|---|---:|---:|---:|---:|
| Axial | 35,149 | 32,651 | 32,638 | **32,722** |
| Surface normal | 35,149 | 32,680 | 32,620 | **32,777** |

Coherent improves two traces in each direction and ties four. At 3B it recovers 5,279 axial profiles against 5,251 for Combined. On paired intact planes all 35,149 are complete in both directions with zero incorrect additions. [Gap and control counts](results/rim-profiles.csv).

On an independent set of [existing letter registrations](https://github.com/nerln/pherc1667-letters), 105 of 131 centers in 7A have nonzero CT with coherent (99 guarded, 89 wide). At intensity 64 or higher the counts are 69, 64 and 56. These are sampled intensities at known positions.

## Nine-row strips

On segment 20231122192640 we use the same two windows selected by the profile study. Each spans nine rows at Z 2751–2759 and 192 columns. The first window ties at 1,728 complete profiles per direction. The second is a deliberately difficult region around a gain on one of the six traces. It is a close-up of that result.

| Columns [6178,6370) | Wide | Guarded | Published Combined | Coherent |
|---|---:|---:|---:|---:|
| Axial | 1,374 | 1,466 | 1,514 | **1,531** |
| Normal | 1,357 | 1,461 | 1,514 | **1,531** |
| Normal with nine distinct voxels | 800 | 877 | 902 | **911** |

[Gap](results/rib-gap.csv) · [Intact control centered at Z 3516](results/rib-control.csv). The control reproduces both windows with 1,728 complete profiles per direction and zero wrong additions under coherent. Neighbouring rows and directions share voxels.

## Replay

Use the [installation instructions and scan terms](README.md). Run each export into a new path. The cache can be shared. Add `--offline` to repeat using only cached responses.

```sh
python -m unittest discover
python ribbon.py first --cache .cache/overlay
python ribbon.py paired --cache .cache/overlay --control
python traces.py lines --cache .cache/overlay --profiles
python rim_test.py reserved.csv --cache .cache/overlay
python new_panel.py replay.csv --cache .cache/overlay
python verify.py native.csv --cache .cache/overlay
```

The strip exporter uses eleven uncut VCPS rows to differentiate across both ends. It writes the nine central rows as TIFXYZ and a Zarr store with XYZ, normals, sample coordinates in ZYX order, and CT, support classes and occupancy for each mode. The two leading direction indices are axial and normal. Use `--span 6178 6370` for just the second window. Select `--save-mode coherent` to reproduce these arrays or `--save-mode guarded` for the first release.

Keep the surface exports, CT samples and cache local. See [credits](NOTICE.md) and [source data terms](https://dl.ash2txt.org/LICENSE.txt).
