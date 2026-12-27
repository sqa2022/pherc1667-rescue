# Recovering the missing bands in PHerc1667

Two masked CT scans of PHerc1667 have black bands through the interior of the scroll. The original 16-bit scans still show the sheets. This tool reads the corresponding voxels, applies the intensity window of each 8-bit scan and exports a registered OME-Zarr crop for tracing or extracting training patches.

The boundaries matter. At 7.91 µm, replacing chunk layers 33–35 would leave **two missing slices** at the start and overwrite **two good slices** at the end. At 3.24 µm the offset is four slices. See [the original report in villa #3146](https://github.com/ScrollPrize/villa/issues/3146).

![Native-resolution sections showing all five gaps and the same sections recovered from the originals](results/sections.png)

Each row cuts through the center of the first tile listed below. Both sides use the same grayscale range. The ticks mark the measured edges of each gap.

## Reproduce the 7A crop locally

Review the [EduceLab Data License](https://dl.ash2txt.org/LICENSE.txt) before accessing the scans. To generate the 8 MiB example shown in the first row, run these commands from the repository root with Python 3.12.

```sh
python -m pip install -r requirements.txt
python rescue.py 7A 13 13 7A.zarr
```

This reads the required chunks from the two source archives. Open `7A.zarr` in an OME-Zarr viewer or read the top-right section in Python.

```python
import zarr

group = zarr.open_group("7A.zarr", mode="r")
tile = group["0"][:]                           # z, y, x = 512, 128, 128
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

The comparison figure uses sections from the [original 16-bit scans](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/) and [masked 8-bit scans](https://data.aws.ash2txt.org/samples/PHerc1667/volumes/).

Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084).
