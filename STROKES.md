# Can the CT in the gap distinguish ink from blank papyrus?

[Per-cube measurements](results/strokes-four.csv) · [Single view](results/strokes-single.csv) · [Transfer](cross_scan.py) · [Scoring](stroke_test.py)

A second scan shows writing across the missing band. We took traces from that scan, transferred their positions into the older one and scored them using only older CT. On sites inside each 128³ cube, how often does the [released Stos teacher](https://huggingface.co/scrollprize/stos) score an ink point above a blank point?

| Input | Supported ink / 3,658 | Supported blank / 4,403 | Pairs scored / 105,153 | One view | Four views |
|---|---:|---:|---:|---:|---:|
| Published gap | 0 | 0 | 0 | 50.00% | 50.00% |
| [Bands](https://github.com/ckchmod/pherc1667-bands) interior, local implementation | 3,044 | 3,584 | 83,932 | 65.70% | 66.04% |
| Guarded | 3,168 | 3,836 | 87,889 | 65.90% | 66.50% |
| Coherent, previous export | 3,289 | 3,914 | 91,184 | 65.83% | 66.41% |
| Reach, reading preview | 3,628 | 4,379 | 103,858 | 69.05% | **70.07%** |
| Entire windowed unmasked donor | 3,658 | 4,403 | 105,153 | 68.21% | 69.39% |

Every cube counts once. For each ink/blank pair within that cube, a win earns one and a loss earns zero. A tie or an unavailable measurement earns half. Under four views, reach improves on core in 25 cubes, ties in 104 and loses in 11. Weighting by the number of pairs instead gives 64.39% for core, 68.19% for reach and 68.27% for the donor. Use Reach for reading. It admits more false fills on [hidden intact slices](RIM.md).

We inspected early results before choosing the four orientations. In the final block layer (Z index 35, 64 cubes), kept aside for that choice, four-view scores are 64.41% on core, 65.98% on coherent, 66.87% on reach and 66.61% on the donor. All layers share the same scroll and can share sheets and strokes.

## Hold the query positions fixed

The [new default](CORNERS.md) supports 3,390 ink points and 4,062 blank points in these cubes. On the same 96,423 pairs, showing Stos only the exported CT gives **66.70%** four-view concordance. Giving Stos the wider Reach volume as context, then rejecting queries without Refined support, gives **68.31%**. Both scores include unavailable pairs as ties. In the final 64 cubes the means are 65.96% and 66.26%. This is a retrospective check. No extra voxel is added to the exported CT by the detector. [Per-cube scores](results/edge-strokes.csv)

## Where the positions came from

The 7.91 µm version of [nerln's traces](https://github.com/nerln/pherc1667-letters/tree/c9d13ee3d9bf71cd38152b357405a494e87deab3) screens out the blank interior. Start with the 2.399 µm version. For each trace point solve for the two coordinates on the fine registered grid and the signed distance along its normal. At the same grid coordinates on the older registration, preserve that distance in microns. Reject missing grid support, offsets over 24 fine voxels and inverse residuals above 0.2 fine voxels.

Of 826,247 points with published counterparts, 819,426 project successfully. Difference from the published coordinates in old voxels is 0.032 at the median, 0.047 at the 95th percentile and 0.147 at most. This checks the coordinate conversion. Both use the same registrations.

* The continuous interval [4222, 4606) contains 52,502 transferred points on 966 ink and 1,469 blank traces across 13 segments.
* For the detector keep the interior [4224, 4605), with all three local coordinates in [8, 116]. This leaves a margin around the stride-four field under all rotations. Retain every native cube with both classes. The 140 cubes cover 8,061 points on 595 traces from 12 segments.
* Rotate each native cube by multiples of 90° in XY, carry the queries through the same rotations about voxel 63.5 and average the four logits. Require a nonzero value in the query's 8 × 8 XY tile at the nearest Z. Use the same checkpoint, crops and eligibility rule for every input.

These are labels derived from finer-scan ink maps and a published reading. Stos training includes PHerc1667. The comparison measures the change in access to known evidence on one scroll. It does not establish a new reading or accuracy on unseen scrolls.

## Reproduce locally

In addition to the repository requirements, install PyArrow and CPU PyTorch. Use [the two trace tables](https://github.com/nerln/pherc1667-letters/tree/c9d13ee3d9bf71cd38152b357405a494e87deab3/stos), the official [model.py](https://github.com/ScrollPrize/villa/blob/f76124709b200dd6ba411bf048378f5761795f89/vesuvius/src/vesuvius/ink_detection/stos/model.py) under the name `stos_model.py` on PYTHONPATH and the [linear teacher checkpoint](https://huggingface.co/scrollprize/stos/tree/38deedbfaee18939b94ecaac7fc7d9d2bd493e6a). Check the published SHA256SUMS. The scorer loads weights with `weights_only=True`. We used PyTorch 2.8 CPU with six threads.

```sh
python cross_scan.py ink_strokes_2.399um.parquet ink_strokes_7.91um.parquet segments selection.npz --fetch
python stroke_test.py selection.npz stos-25.57m-linear-fs4.pt four.csv --cache cache
python stroke_test.py selection.npz stos-25.57m-linear-fs4.pt single.csv --cache cache --offline --single
python stroke_test.py selection.npz stos-25.57m-linear-fs4.pt edge.csv --cache cache --offline --edge
python -m unittest test_strokes
```

The first step reads 14 pairs of TIFXYZ grids. The second caches only the cubes in the comparison and the necessary preview layers. Keep registrations, scan data, local selections and generated images under their source terms. [Writing-face test](https://github.com/sqa2022/rectobridge/blob/main/FACE.md) evaluates the same points after extracting surfaces.

Credit to nerln (2026), Angelotti et al. (2026) for the text and the Vesuvius Challenge for scans, segments, maps and Stos. See [data terms](https://github.com/nerln/pherc1667-letters/blob/c9d13ee3d9bf71cd38152b357405a494e87deab3/LICENSE-DATA.md).
