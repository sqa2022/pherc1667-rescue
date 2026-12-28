# Review the last 28 planes at the fine-scan rim

In six difficult columns of intact CT, [Context](CONTEXT.md) restores 6,660,216 positive voxels. An optional review layer raises that to **6,721,432**. In one previously blank column it recovers 57,341 of 5,203,475 missing voxels. It adds 3,875 in a second column. One of the six still has no coverage. The same six columns yield 4,485,642 with the Bands wide rule and 3,363,255 with Combined. [Matched controls and sources](CONTEXT.md#matched-test-results)

## Inspect an actual gap

Train the small [Context model](CONTEXT.md#try-it-locally) locally and keep the cache and crops private. These three examples cover all new support in the four real 3.24 µm bands on our fit. All three are in 3A.

```sh
python crop.py 324 --context local.npz --ends --box 2272 2304 6016 6144 6016 6144 --cache cache --output edge-a --view
python crop.py 324 --context local.npz --ends --box 2272 2304 6656 6784 4608 4736 --cache cache --output edge-b --view
python crop.py 324 --context local.npz --ends --box 2272 2304 6144 6272 5760 5888 --cache cache --output edge-c --view
```

Open each folder's `index.html`. Turn on **Include review candidates** and **Highlight additions**. Pink marks support label 3. The crops have 25,005, 27,296 and 3,879 new positive voxels. We read all three OME-Zarr volumes back and checked that zeroing exactly those labelled 3 reproduced Context byte for byte, including the four surviving planes. No reference mask exists inside a real gap. Treat the 56,180 values as candidates. The standard modes leave this layer off.

## Which cells are eligible?

At each end a 32-plane bin partly overlaps the gap. Four planes are missing in the first bin and 28 in the last. The [rule](rim_context.py) uses the two visible faces and the adjacent three donor planes. The checks are applied together.

- At least two cells of clearance on the far side and at least two more on the near side.
- Intensity span at most eight across both faces and three donor values. All three tree scores must be below −3 and all three network logits below −1.
- Near-face intensity at least 52, clearance at least five and a gain of at least half a cell approaching the gap from the next visible plane.
- At least half the bin must fall inside the gap. The short end failed a native test below.

We add only to vacant subcells. The overlay still skips any populated native 128 × 128 plane and only copies positive windowed donor values inside the missing interval.

## Checking the retained cells

For 170 intervals, move a 384-plane gap so its right end falls just above an existing [probe](end_test.py). Skip sites outside the interval. The initial rule used just the first two tests above. It touched 12,382 preview cells at that end. We compared their masked and unmasked means only after making the predictions. At all 129 cells where the donor was brighter by more than ten, a native read confirmed errors. The four surviving planes alone showed a discrepancy in only one of those cells.

We added the brightness and clearance checks. We also tested 113 more intervals aligned four planes before chunk boundaries. Each number below comes from checking actual native proposals against the original masked data, after clipping to the interval and excluding existing support.

| [Readback](results/ends-review.csv) | Intervals | Cells | With errors | Exact additions | Wrong additions |
|---|---:|---:|---:|---:|---:|
| Initial rule, flagged cells only | 170 | 129 | 129 | 1,274,968 | 2,346,378 |
| Revised, long end | 170 | 161 | 0 | 4,079,670 | 0 |
| Revised, long end, aligned | 113 | 38 | 0 | 957,564 | 0 |
| Revised, short end, aligned | 113 | 36 | 1 | 134,902 | 256 |

The last row led us to exclude the short end. These are development controls. Intervals overlap and share the same scan. The two retained rows cover all 199 selected cells at those heights. In the narrower [nine-plane check](results/ends-shifted.csv), just two of 904 sites gained signal (27,546 exact, zero wrong). That check reuses the first panel. Keep the totals separate. All gains on the [146 fine-scan native controls](results/ends-native.csv) came from the two boundary columns above.

```sh
python end_test.py native local.npz native.csv --cache cache
python end_test.py shifted local.npz shifted.csv --cache cache
python end_review.py local.npz review.csv --cache cache
```

The first two commands give per-site counts. The linked summaries count a site as changed if it has an addition, or a height as changed when the preview includes at least one new cell. The [last command](end_review.py) reads the selected cells with HTTP range requests, including the rejected variants. Use `--offline` for a cached repeat. See [data access and credits](README.md).
