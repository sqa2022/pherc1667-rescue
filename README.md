# PHerc1667 Rescue

Five black bands interrupt two masked CT scans of PHerc1667. The original 16-bit scans still show the papyrus. Rescue reads those voxels at their native coordinates, applies the intensity window of the masked scan and exports a registered OME-Zarr crop. A support mask lets you switch between the published scan and the repair.

In [two tests on deliberately hidden slabs](#checks-on-real-ct), the recovered values matched all **14,680,064** published bytes. Across 110 development columns from both scans, the [edge recovery methods](CONTEXT.md) restored **269,682,968** nonzero bytes with no incorrect additions.

[Generate the five examples](#inspect-a-repair) · [Recover a tile](#strict-interior-recovery) · [Check the edge](#recover-the-edge-of-a-sheet) · [Inspect ink traces](#read-through-the-7a-gap)

## Inspect a repair

Use Python 3.12 and the [EduceLab scans](#data-and-license). The dry run estimates the download. The last command reads the required chunks and builds the viewer locally.

```sh
python -m pip install -r requirements.txt
python crop.py 791 --box 4158 4670 1664 1792 1664 1792 --output one.zarr --dry-run
python crop.py 791 --box 4158 4670 1664 1792 1664 1792 --output one.zarr --cache .cache/overlay --view
```

Open `one.zarr/index.html`, select **XY** and enable **Highlight additions**. Click the sheet to see its native coordinates and the two perpendicular sections.

To generate the gallery for all five bands, run

```sh
python examples.py five --view --cache .cache/overlay
```

Open `five/index.html`. With a populated cache, add `--offline` and use a fresh output directory to regenerate the crops.

## Recover the edge of a sheet

[Inspect winding 11 beside the original CT](CARRY.md). Click a surface to locate it in the scan. At the real 3C gap the optional Carry layer adds signal at 14 mesh vertices to ScrollLab’s preview. On a nearby intact slab you can compare both repairs with the published reference.

For a thin edge on the 3.24 µm scan, try [Flank](FLANK.md). On ScrollLab's two hidden edge columns it recovered **1,520,404 of 1,882,789** nonzero voxels (80.75%) with zero false fills. At the real 3C gap, w011 surface coverage rose from 82 to **521 of 649** vertices. The viewer lets you inspect these additions separately. [Results across 169 columns](results/flank-scores.csv)

```sh
python crop.py 324 --mode flank --box 11132 11260 3968 4096 7552 7680 --output w011.zarr --view
```

Open `w011.zarr/index.html` and select **Include review candidates**. Switch on **Highlight additions** to see them in pink.

The outline can move across a gap. The default `refined` mode follows the edge in 16-voxel steps. On [six boundary columns](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles/blob/main/BOUNDARY.md), it recovered 6,533,523 nonzero bytes without a wrong addition. On the 3.24 µm scan, the optional [context model](CONTEXT.md#try-it-locally) uses both outlines and seven source planes. It raised the count on the six columns to 6,660,216.

- [Compare edge rules](CORNERS.md) on [six difficult columns](results/edge-boundary.csv) and [whole slabs](results/edge-preview.csv).
- [Inspect the ends of the 3A gap](ENDS.md) with `--ends`. [Control results](results/ends-review.csv) · [Context review](results/context-review.csv)
- [Read sparse rows](SPARSE.md) or [compare the five examples](EDGE.md).

## Read through the 7A gap

We transferred 2,435 ink and blank traces from a finer scan. With the same four-view detector on 140 cubes, the Reach preview supported 103,858 local ink/blank pairs, up from 83,932 with the Bands interior rule. Mean concordance rose from **66.04% to 70.07%**. Reach includes more of the rim and admits more false fills in the [masked controls](RIM.md).

**[Ink and blank comparisons](STROKES.md)** · [140 cubes](results/strokes-four.csv) · [Writing-face reconstruction](https://github.com/sqa2022/rectobridge/blob/main/FACE.md)

## Read directly in Python

```python
import numpy as np
from overlay import Overlay
from rescue import COARSE
from source import Remote
from virtual import open_zarr

reader = Overlay(Remote(COARSE, ".cache/overlay"))
g = open_zarr(reader)
roi = np.s_[4158:4670, 1664:1792, 1664:1792]
intensity = g["0"][roi]
source = g["labels/support/0"][roi]
original = np.where(source, 0, intensity)
print(np.count_nonzero(source))  # 6256519 in this snapshot
```

The group has the native scan shape. Use bounded slices or point coordinates to avoid a multi-terabyte request. For joint channel reads, use `reader.read(roi)`, `reader.blocks(roi)` or `reader.points(zyx)`. For local arrays, replace `Remote` with `source.Arrays(scan, masked0, raw0, masked5, raw5)`.

## Strict interior recovery

Generate the 8 MiB interior example from the two archives with

```sh
python -m pip install -r requirements.txt
python rescue.py 7A 13 13 7A.zarr
```

Open `7A.zarr` in an OME-Zarr viewer or read the middle XZ section in Python.

```python
import zarr

group = zarr.open_group("7A.zarr", mode="r")
tile = group["0"][:]  # z, y, x = 512, 128, 128
origin = group.attrs["recovery"]["origin_zyx"]  # [4158, 1664, 1664]
section = tile[:, 64, :].T
```

The first and last 64 slices are unchanged context. Add the origin to a crop index to get the corresponding level-0 voxel in the masked scan. The OME transforms express that same placement in micrometers relative to voxel zero.

## Extract another tile

```sh
python rescue.py 3C 30 30 tile.zarr
```

Arguments are the band, **Y and X chunk indices** and a new output path. For a point at (z, y, x), use `y // 128` and `x // 128`. The command reads only the needed chunks of both public arrays. It stores successful responses under `.cache` and writes a separate single-scale Zarr v2 group. Use a new `--cache` directory to check for upstream revisions.

| Band | Scan | Level-0 z interval, end excluded | Slices | Tested (cy, cx) |
|---|---|---|---:|---|
| 7A | 7.91 µm | [4222, 4606) | 384 | (13,13), (10,12), (16,16) |
| 3A | 3.24 µm | [1788, 2300) | 512 | (30,30) |
| 3B | 3.24 µm | [2428, 2812) | 384 | (30,30) |
| 3C | 3.24 µm | [11132, 11260) | 128 | (30,30), (35,27) |
| 3D | 3.24 µm | [19324, 19580) | 256 | (30,30) |

The interior solver requires a blank target, an exact match on both 64-slice flanks and at least 80% nonzero coverage on each converted plane. It treats a missing chunk as blank only inside a masked gap. For a changing outline, use the [edge reader](#recover-the-edge-of-a-sheet).

## How the intensities were recovered

The [reported gaps](https://github.com/ScrollPrize/villa/issues/3146) start two slices before a chunk boundary at 7.91 µm and four slices before one at 3.24 µm. The solver uses the exact intervals above. Matching flanks give the same level-0 coordinates in both scans despite the difference in total depth.

For each scan, `evaluate.py` uses only the 64 planes preceding the first test gap at the first tile to estimate its intensity window. It fits the centers of the unsaturated output bins against distinct raw intensities and searches the integer endpoints within four counts of the fit. One pair in each search matches every sampled bin.

| Original scan ID | Low | High |
|---|---:|---:|
| 20231117161658 | 12,240 | 59,440 |
| 20231107190228 | 12,460 | 61,260 |

For a raw voxel `v`, compute `floor(255 × (clip(v, low, high) − low) / (high − low))` in widened arithmetic. There is no spatial interpolation.

## Checks on real CT

At eight sites, all **16,777,216** flanking voxels matched the masked data, including zeros. Inside 2,560 blank tile slices the original scans supplied **41,210,665** nonzero values. To test accuracy we hid two intact slabs elsewhere and compared the restored values with the published bytes.

| Held-out slab, z and (cy, cx) | Voxels | Blank MAE | Linear z MAE | High byte MAE | Recovered MAE | Wrong bytes |
|---|---:|---:|---:|---:|---:|---:|
| 7.91 µm [5120, 5504), (12,15) | 6,291,456 | 61.65 | 32.29 | 30.65 | 0 | 0 |
| 3.24 µm [12800, 13312), (33,34) | 8,388,608 | 50.92 | 26.00 | 35.47 | 0 | 0 |

MAE is the mean absolute error on the 0–255 scale, including zeros. Linear z interpolates between the last and first intact planes at each (y, x). High byte uses the original scan shifted right by eight bits. The last column counts errors after recovery.

```sh
python -m unittest -v
python evaluate.py --output reproduced
```

The unit tests run offline. The evaluation downloads the test regions and verifies the intensity windows, gap boundaries and exported crops. [Per-tile measurements and checksums](results/measurements.json)

## Data and license

The [MIT license](LICENSE) covers the code. The CT data used here come from **EduceLab-Scrolls**, © EduceLab / University of Kentucky. Both [2023 PHerc1667 scans](https://scrollprize.org/data_browser/PHerc1667) are subject to the [EduceLab Data License](https://dl.ash2txt.org/LICENSE.txt). Keep downloaded data and generated crops local unless you have written approval from Vesuvius Challenge to redistribute them.

The local comparison uses [original 16-bit scans](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/) and [masked 8-bit scans](https://data.aws.ash2txt.org/samples/PHerc1667/volumes/). The five example regions, control designs and baselines are credited in [the experiments](EDGE.md) and [notices](NOTICE.md).

Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084).
