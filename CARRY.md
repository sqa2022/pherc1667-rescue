# Inspect the rim of winding 11

At the real 3C gap, ScrollLab reaches **223 of 295** mesh vertices in edge tile (31, 59). Carry reaches **237**. The two other tiles are unchanged. Click the new strip to see exactly which CT slice it came from. A second page repeats the comparison on a nearby intact slab with its published mask hidden during prediction.

## Open the two views

Use the [Rescue environment and data terms](README.md#data-and-license). This example runs the boundary filter in Muhammad Asad Ashraf’s [ScrollLab](https://github.com/asaddewan1/ScrollLab-PHerc1667/tree/9c6be0825ffd74012f2b0327dd8dd7e9c7695550) and adds a separate proposal from each pair of visible edges. Run from the Rescue repository.

```sh
git clone https://github.com/asaddewan1/ScrollLab-PHerc1667.git ../ScrollLab-PHerc1667
git -C ../ScrollLab-PHerc1667 checkout 9c6be0825ffd74012f2b0327dd8dd7e9c7695550
python carry_view.py ../ScrollLab-PHerc1667 private/w011
```

Open `private/w011/index.html` in a recent browser. The top row samples the same w011 chart in each volume. The lower row shows the corresponding XY slice. The cyan line follows the chart, and the yellow ring marks the selected location. Use **Highlight additions** to mark the change in pink. Follow **Inspect center 410** to compare both repairs with the hidden reference. The output files contain scan data and stay local.

The real gap has no intact mask for comparison. [Across three tiles](results/carry-coverage.csv), **534 → 548** of 649 original w011 vertices have a nonzero sample. Direct conversion reaches 648 and includes signal beyond the papyrus. The viewer shows a local chart near column 386. The vertex count covers every in-bounds w011 column in the 56-row strip.

## Export or undo the change

```sh
python carry_crop.py ../ScrollLab-PHerc1667 private/pair --tile 31 59
```

Each OME-Zarr crop includes a local viewer and the same physical origin. The combined crop keeps every ScrollLab voxel. Label 3 marks only the additional CT values. Setting those voxels to zero restores the ScrollLab crop. Setting all labelled voxels to zero restores the published crop. Populated planes stay intact.

## Which samples changed?

We replayed [ScrollLab’s published windows](https://github.com/asaddewan1/ScrollLab-PHerc1667/blob/9c6be0825ffd74012f2b0327dd8dd7e9c7695550/boundary_expected.json) on the 3.24 µm scan. The scorer checks each baseline row before reporting a comparison. Twenty-one of 42 primary windows have a masked reference. The shifts overlap each other and the primary windows.

| [Surface samples](results/carry-surface.csv) | Positive | ScrollLab exact | With Carry | False fills, before → after |
|---|---:|---:|---:|---:|
| 21 primary windows | 145,465 | 129,045 | 129,801 | 0 → 0 |
| Center 410, included above | 8,979 | 3,656 | 4,412 | 0 → 0 |
| Shift by 16 planes, two centers | 24,855 | 17,822 | 18,248 | 0 → 0 |
| Ten other shifts, two centers each | 210,872 | 146,866 | 152,998 | 0 → 0 |

The **756** additional exact primary samples all come from center 410. A sample counts as exact when its trilinear interpolation equals the nonzero reference. A false fill puts signal where the reference was zero. None of the previously exact samples on these grids changed.

We also displaced each sample at centers 398 and 410 by ±2 and ±4 voxels in X and ±3 along the normal. The [six offsets](results/carry-offsets.csv) on the primary pair gained 4,973 exact samples, with zero false fills. On the ten other shifts the exact count rose from 853,153 to 893,264, but 748 previously exact samples changed and false fills rose from 6,857 to 7,796.

## How far to carry an edge

[Carry](carry.py) reads 20 planes on each side and the original CT inside the gap. Each face votes on the 8-voxel mask grid. A wide stable core can continue for four cells. When an edge recedes at one end and advances at the other at a similar speed, the rule follows it for six. When both broad faces narrow, the extension stops halfway and requires nearby support across the gap. A local CT trough blocks a proposed addition. Mesh coordinates enter only at display and scoring time.

The extra coverage comes with a cost away from the mesh. These counts are for all voxels in each window. The first three panels informed development. An earlier rule that also trimmed the seed lost 710,712 correct voxels and added 315,495 false fills on the 61 edge tiles. We dropped trimming and tested the final rule on 30 new tiles at eight other heights.

| Panel | Correct nonzero voxels, ScrollLab → with Carry | False fills, ScrollLab → with Carry |
|---|---:|---:|
| [21 primary windows](results/carry-surface.csv) | 27,341,068 → 27,507,105 | 108,986 → 125,618 |
| [32 development tiles](results/carry-development.csv) | 13,307,715 → 13,377,859 | 3,140,738 → 3,164,801 |
| [61 edge tiles](results/carry-transfer.csv) | 35,732,808 → 35,946,581 | 1,793,800 → 1,849,380 |
| [30 new tiles](results/carry-confirm.csv) | 14,426,357 → 14,428,405 | 1,310,574 → 1,320,814 |

Only one new tile changed, at Z 8628, Y tile 6, X tile 33. It gained 2,048 correct voxels and 10,240 false fills. Use this layer to inspect w011 with the scan open. The default Rescue export stays unchanged.

## Replay

[Tile list](results/carry-plan.csv) · [Sampling and checks](carry_check.py) · [Credits](NOTICE.md#scrolllab)

Each edge site has a partly occupied mask on both sides at preview scale. We split the outline into eight angular sectors and chose the tile nearest half coverage across its two faces, breaking ties towards the outside. For the final eight heights we alternated even and odd sectors and skipped two empty sectors. The fixed coordinates determine the replay. The development rows are the aligned pilot and validation windows of the [Flank plan](results/flank-plan.csv).

```sh
python carry_check.py surface ../ScrollLab-PHerc1667 surface.csv
python carry_check.py offsets ../ScrollLab-PHerc1667 offsets.csv
python carry_check.py development ../ScrollLab-PHerc1667 development.csv
python carry_check.py transfer ../ScrollLab-PHerc1667 transfer.csv
python carry_check.py confirm ../ScrollLab-PHerc1667 confirm.csv
```

Use fresh output names. Allow about 2 GiB for the full input cache. All three commands (`carry_view.py`, `carry_crop.py`, `carry_check.py`) accept `--cache PATH` and `--offline`.
