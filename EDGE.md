# How far can we repair a missing mask?

This page records the original guarded rule. The [later rim test](RIM.md) and [current default](CORNERS.md) extend that experiment.

The same papyrus survives in an unmasked CT acquisition. Converting those measured intensities is straightforward. Finding where to stop is the hard part. Near the rim a misplaced boundary copies signal into holes or onto the surrounding material.

## A fresh test at the rim

We hid 96 short test regions across eight intervals, then compared the output with the published bytes. Each region contains nine full 128 × 128 slices. We chose locations by distances from the two surviving outlines and excluded XY columns in earlier panels. The model and decision rules were fixed before fetching these native samples. The intervals reuse heights from previous development. This tests new positions on the same two scans.

| Rule | Exact nonzeros restored | Wrong additions | Fraction of 12,498,719 nonzeros |
|---|---:|---:|---:|
| Interior | 2,855,512 | 0 | 22.85% |
| Wide | 5,621,080 | 0 | 44.97% |
| Guarded | 7,806,830 | 519 | 62.46% |
| Reach | 11,035,633 | 27,899 | 88.29% |

Guarded restored more correct samples than wide in **52 regions** and tied in **44**. All 519 mistakes occurred in one 7.91 µm region at Z 3203–3211, tile (6,5). The conservative setting is available for workflows sensitive to any material outside the original mask. [Per-region values](results/new-panel.csv).

## Choose support for the job

The two control planes are immediately outside the blank interval at level 5. The largest connected foreground region common to both defines interior clearance. The selectable modes are:

- `core` uses the interior distances of [PHerc1667 Bands](https://github.com/ckchmod/pherc1667-bands). Four preview cells at 7.91 µm and twenty at 3.24 µm are excluded from the edge.
- `wide` uses a fixed four-cell exclusion at both resolutions.
- `guarded` retains the interior. On the rim a separate small tree ensemble for each scan estimates the risk of copying masked-out material. Decisions use signed distances from both flanks, differences between raw and masked intensities at the flanks, and local CT density and texture at four scales. The coarse scan requires sustained support. The fine scan allows depth-dependent decisions when the surrounding tile also has support.
- `coherent` checks neighbouring evidence before extending the rim. The default `refined` and the wider `corners` subdivide cells at the edge. See [the decision rule](CORNERS.md).
- `reach` adds exploratory candidates to guarded for visual inspection. The viewer hides them initially.

The only input from the target masked slab during **application** is a veto. Any signal in the aligned native 128 × 128 plane protects the whole plane, even when a request covers a smaller area. The overlay is bounded by the five published intervals. The source byte always comes from the calibrated original at the same coordinate. No extrapolation supplies a missing voxel intensity. The base preview has 32-voxel cells. Refined and Corners accept individual 16-voxel octants.

The addition map is binary. The support map uses 0 for unchanged, 1 for interior, 2 for contour and 3 for optional review. A measured zero stays unchanged. Masking out 3 exactly recovers guarded output from a reach crop. Masking out all additions recovers the input.

## Shared examples and development

[Five examples](results/examples.csv) match all ten pre/post hashes in [Bands](https://github.com/ckchmod/pherc1667-bands/blob/main/results/examples.csv), including **26,757,655** nonzero additions. These are real losses. There is no intact mask reference at these locations.

For accuracy testing we simulated full deletions in intact locations. A correct restoration must equal a positive reference byte exactly. Any proposed nonzero different from the reference counts as a wrong addition. No masked samples in the hidden interval enter the decision. The first two panels use published test designs. We used these results and three further panels to refine the thresholds. The first pass on the 32-column panel made 3,662 errors. A subsequent run on the 48-column panel made 33,536. Both panels are now development data. The fresh test above was collected separately.

| Native panel | Core | Wide | Guarded | Nonzero reference |
|---|---:|---:|---:|---:|
| [Bands, 40 regions](https://github.com/ckchmod/pherc1667-bands/blob/main/results/second.csv) | 4,304,896 | 4,496,016 | 4,511,341 | 4,543,570 |
| [110 columns](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles/blob/main/PROFILES.md) | 186,210,115 | 231,728,957 | 253,524,580 | 445,293,305 |
| Eight more fine columns | 16,331,994 | 40,542,996 | 40,672,461 | 40,672,461 |
| 32 columns at four heights | 54,228,545 | 116,083,982 | 135,096,926 | 205,480,869 |
| 48 columns at eight heights | 55,980,390 | 104,415,113 | 127,914,376 | 199,619,477 |

Across these 238 regions, guarded exceeded wide on 59, tied on 169 and trailed on ten by correct count. Guarded and core made zero wrong additions in the final development replay. Wide made 521,630 in four regions. Reach made 5,496,112 in 47. [All modes and locations](results/native.csv).

A separate [preview stress test](results/stress.csv) sweeps 475 overlapping gaps of 4, 8, 12 and 16 preview planes, including 127 fitting windows. Of 92,596,457 cells above intensity 16, guarded covered 82,954,979 and wide covered 81,988,842. The same rules selected 2,273 and 16,169 completely dark cells respectively. These counts describe support geometry at level 5. Native verification above checks individual bytes.

## Sample a surface

```sh
python traces.py tracks --profiles --cache .cache/overlay
```

This reads three ordered rows per test from the official VCPS files and requests only nine native planes of each touched chunk. The six real intersections and matched intact rows use [the native profiles protocol](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles/blob/main/evidence/profiles.md). Each intact row uses its own XY coordinates. For each site we query nine slots along the scan axis and nine along the estimated surface normal. A complete profile has signal somewhere in the aligned 8 × 8 tile at every slot. The measured sample itself may be zero. Nearest sampling of a normal can visit a voxel twice.

| 35,149 real sites | Axial complete | Normal complete |
|---|---:|---:|
| Input | 0 | 0 |
| Core | 31,608 | 31,586 |
| Wide | 32,622 | 32,602 |
| Published combined | 32,638 | 32,620 |
| Guarded | **32,651** | **32,680** |
| Reach | 33,276 | 33,391 |

Guarded's small net gain over combined spans two segments. On 20240304161941 it gained 30 axial profiles. On 20231122192640 it lost 17. Four other segments tied. At the intact controls, guarded, wide and combined reproduced all nine bytes at all 35,149 points in both directions. Reported combined scores come from the linked study. We replayed core, wide, guarded and reach locally. [Per-segment results](results/profiles.csv).

Open `tracks/profiles.zarr` by segment ID. Each group holds native XYZ and unit vectors. The axial and normal subgroups contain `ct`, `zyx`, `active` and the proposed `support` class for each slot, including measured zeros. For arbitrary points, call `profiles.sample(reader, xyz, vectors)` with N × 3 arrays. This general overlay path returns the actual change labels.

As an external check we sampled the centers in [nerln's letter placements](https://github.com/nerln/pherc1667-letters) with continuous 7.91 µm Z in [4222,4606). Of 131 segment rows, the published volume had no nonzero centers. Core and wide gave 89, guarded 99 and reach 127. At a CT threshold of 64 the counts were 56, 56, 64 and 85. These measure available CT at existing registrations. They do not count recognized letters. See [credits and terms](NOTICE.md).

## Replay

Use the dependencies and Python version in the [README](README.md). The native replay needs several GiB of private cache space. Specify `--panels bands40` to start with the smaller panel. Use an empty cache for new server reads and `--offline` to replay cached inputs. Output paths must be new.

```sh
python -m unittest discover
python verify.py native.csv --cache .cache/overlay
python new_panel.py new-panel.csv --cache .cache/overlay
python stress.py stress.csv --cache .cache/overlay
python centers.py private/letters.csv --cache .cache/overlay
```

The two model files are numeric tables. No learning package is needed at inference. To refit, use scikit-learn 1.10.0, NumPy 2.5.3 and SciPy 1.18.1. `learn.py` uses the pinned version's internal node format and checks exported decision scores against the fitted implementation. It samples 207,000 and 936,000 preview locations respectively. The fit excludes real gaps and the native controls. A positive target means the converted raw preview exceeds the masked preview by more than three. Thresholds operate on decision scores, without probability calibration.

```sh
python learn.py fitted --cache .cache/overlay
```

Each lab replay used locally cached scan responses. The CLI can fetch those same inputs from the two source archives. Keep all downloaded data, derived volumes, viewer pages and surface coordinates private under the [EduceLab Data License](https://dl.ash2txt.org/LICENSE.txt).
