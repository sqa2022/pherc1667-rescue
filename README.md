# Recovering the missing bands in PHerc1667

Two masked CT scans of PHerc1667 have black bands through the interior of the scroll. The original 16-bit scans still show the sheets. This tool reads the corresponding voxels, applies the intensity window of each 8-bit scan and exports a registered OME-Zarr crop for tracing or extracting training patches.

The boundaries matter. At 7.91 µm, replacing chunk layers 33–35 would leave **two missing slices** at the start and overwrite **two good slices** at the end. At 3.24 µm the offset is four slices. See [the original report in villa #3146](https://github.com/ScrollPrize/villa/issues/3146).

## Read through the 7A gap

**[Ink and blank comparisons](STROKES.md)** · [140 cubes](results/strokes-four.csv) · [Writing-face reconstruction](https://github.com/sqa2022/rectobridge/blob/main/FACE.md)

We transferred 2,435 traces from a finer scan into the gap. With the same four-view ink detector, the interior rule exposes 83,932 local ink/blank pairs. The reading preview exposes 103,858. Average concordance across the 140 cubes rises from 66.04% to 70.07%. For a conservative CT export use the default below.

## Recover the edge of a sheet

[Read the six midpoint rows together](SPARSE.md) to get 632,682 CT and support samples with a choice of one to four donor reads per native chunk.

**[Optional 3.24 µm model](CONTEXT.md)** · [Native review of suspect additions](results/context-review.csv)

The [end review layer](ENDS.md) adds 61,216 exact voxels in two hard boundary controls. With `--ends`, the local reader can show and hide the new candidates in the real 3A gap. [Review the native tests](results/ends-review.csv) before using the layer.

Use `--context local.npz` with a locally fitted model to follow an edge using the outlines and seven donor planes. On 110 control columns the two-scan pipeline recovers 269,682,968 exact positive bytes with zero wrong additions. On six difficult columns it recovers 6,660,216. On eight other columns the narrowing-outline check brings the total to 40,672,461, ahead of the Bands wide rule by 129,465. The [recipe](CONTEXT.md#try-it-locally) includes a reversible crop and the tests that led us to reject 49 risky cells.

**[New edge tests](CORNERS.md)** · [Six difficult columns](results/edge-boundary.csv) · [Whole-slab diagnostics](results/edge-preview.csv) · [Five examples](EDGE.md)

The reader can follow a receding edge in steps of 16 voxels. On six [boundary columns](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles/blob/main/BOUNDARY.md) the default `refined` mode recovers 6,533,523 correct nonzero bytes and makes no wrong additions. Across six real traces it supports 33,022 of 35,149 normal profiles. Use `--mode corners` to inspect a larger area in long gaps, or `--mode coherent` for the previous release. Every change carries a reversible label.

Review the [EduceLab Data License](https://dl.ash2txt.org/LICENSE.txt) before accessing the scans. With Python 3.12, use the first command below to install dependencies. The second prints an estimate without making network requests. The third exports one volume with two labels and an offline viewer.

```sh
python -m pip install -r requirements.txt
python crop.py 791 --box 4158 4670 1664 1792 1664 1792 --output one.zarr --dry-run
python crop.py 791 --box 4158 4670 1664 1792 1664 1792 --output one.zarr --cache .cache/overlay --view
```

Open `one.zarr/index.html` locally. Set **Section** to XY and switch on **Highlight additions**. Click to read the source and native coordinate. The XZ and YZ cuts follow the selection. The complete local gallery, including all three Zarr channels, takes one command.

```sh
python examples.py five --view --cache .cache/overlay
```

The gallery checks ten reference digests and reads all five exported crops back from disk. Open `five/index.html` to navigate the bands. Add `--offline` with a populated cache and a fresh destination to replay.

### Read directly in Python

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

The group has the native shape. Use bounded slices or point coordinates. A whole-array request can fetch terabytes. For simultaneous access to all channels use `reader.read(roi)`, `reader.blocks(roi)` or `reader.points(zyx)`. Local users can pass `source.Arrays(scan, masked0, raw0, masked5, raw5)` instead of `Remote`.

## Strict interior recovery

The original tool requires two exactly matching 64-plane flanks. To generate its 8 MiB example, run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python rescue.py 7A 13 13 7A.zarr
```

This reads the required chunks from the two source archives. Open `7A.zarr` in an OME-Zarr viewer or read the top-right section in Python.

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

Use this for **interior tiles**. The original acquisition has no matching exterior mask. The tool rejects a nonblank target, any mismatch on either 64-slice flank, or a plane with less than 80% nonzero coverage after conversion. A missing chunk counts as a blank only for the masked scan and only wholly inside a gap. These checks cannot recover the outline of a mask that moves through a gap. Inspect any new site near the rim before using it.

## How the intensities were recovered

The two sources have different total depths. Rescaling z to fit would move the structures. The matched flanks instead support using identical level-0 coordinates at the tested sites.

For each scan, `evaluate.py` uses only the 64 planes preceding the first test gap at the first tile to estimate its intensity window. It fits the centers of the unsaturated output bins against distinct raw intensities and searches the integer endpoints within four counts of the fit. One pair in each search matches every sampled bin.

| Original scan ID | Low | High |
|---|---:|---:|
| 20231117161658 | 12,240 | 59,440 |
| 20231107190228 | 12,460 | 61,260 |

For a raw voxel `v`, compute `floor(255 × (clip(v, low, high) − low) / (high − low))` in widened arithmetic. There is no spatial interpolation.

## Checks on real CT

Across the eight sites, all **16,777,216** flank voxels matched the published masked data, including zeros. The original scans returned **41,210,665** nonzero values in the 2,560 blank tile slices. That measures coverage. To measure accuracy, I hid intact slabs at two other locations and compared each recovered byte with the published value.

| Held-out slab, z and (cy, cx) | Voxels | Blank MAE | Linear z MAE | High byte MAE | Recovered MAE | Wrong bytes |
|---|---:|---:|---:|---:|---:|---:|
| 7.91 µm [5120, 5504), (12,15) | 6,291,456 | 61.65 | 32.29 | 30.65 | 0 | 0 |
| 3.24 µm [12800, 13312), (33,34) | 8,388,608 | 50.92 | 26.00 | 35.47 | 0 | 0 |

MAE is the mean absolute error on the 0–255 scale, including zeros. Linear z interpolates between the last and first intact planes at each (y, x). High byte uses the original scan shifted right by eight bits. The last column counts errors after recovery.

```sh
python -m unittest -v
python evaluate.py --output reproduced
```

The unit tests work offline. The evaluation downloads the test regions, re-estimates the windows, checks the gap edges, reads back each exported crop and verifies positions and values. [Measurements](results/measurements.json) include per-tile counts and SHA-256 digests of the contiguous array bytes. Tested on 27 December 2026 with Python 3.12, NumPy 2.5.3, Zarr 3.4.2 and Pillow 13.

## Data and license

The [MIT license](LICENSE) covers the code. The CT data used here come from **EduceLab-Scrolls**, © EduceLab / University of Kentucky. Both [2023 PHerc1667 scans](https://scrollprize.org/data_browser/PHerc1667) are subject to the [EduceLab Data License](https://dl.ash2txt.org/LICENSE.txt). Keep downloaded data and generated crops local unless you have written approval from Vesuvius Challenge to redistribute them.

The local comparison uses [original 16-bit scans](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/) and [masked 8-bit scans](https://data.aws.ash2txt.org/samples/PHerc1667/volumes/). The five shared examples, control designs and baselines are credited in [the experiments](EDGE.md) and [notices](NOTICE.md).

Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084).
