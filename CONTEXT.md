# Checking the outline of a missing layer

A missing layer can cut a sheet at an angle. At the same XY position the sheet may be inside the scroll on one side of the gap and outside on the other. This optional mode takes the two surviving outlines and a small volume of the unmasked scan to decide which 16³ cubes to copy. The network never generates CT values.

## Try it locally

Use the [regular environment](README.md) plus CPU PyTorch (tested on 2.8.0). Only the 3.24 µm scan uses the network. For 7.91 µm use `refined` as before. Keep the training output, crops and cache private.

```sh
python rim_context.py local.npz --cache cache
python crop.py 324 --box 2428 2812 3968 4096 3968 4096 --context local.npz --output part --cache cache --view
```

Open `part/index.html` or read the OME-Zarr crop. The illustration is an interior control. Labels 1 and 2 distinguish the interior from the inferred rim. To undo an addition, set labelled voxels to zero. The reader preserves any original 128 × 128 plane containing signal. A model is optional. Without one the default remains [Refined](CORNERS.md).

## Matched test results

Hide an intact interval and compare every proposed positive byte to the original. A mistake includes putting signal outside the mask. On each of the following panels both Refined and Context made zero wrong additions. In the mixed panels both methods use the same results for 7.91 µm. These are development comparisons.

| Nonzero bytes recovered | Refined | Context | Published Combined | Bands wide rule |
|---|---:|---:|---:|---:|
| 40 patches | 4,479,414 | 4,501,657 | — | 4,496,016 |
| 110 columns | 268,467,235 | 269,682,968 | 212,580,650 | 231,728,957 |
| Eight extra | 39,834,334 | 40,672,461 | 36,983,963 | 40,542,996 |
| 32 locations | 131,926,908 | 135,912,256 | — | 116,083,982 |
| 48 locations | 126,906,092 | 128,088,961 | — | 104,415,113 |
| Six boundary columns | 6,533,523 | 6,660,216 | 3,363,255 | 4,485,642 |

[238 comparisons](results/context-native.csv) · [Six at the boundary](results/context-boundary.csv) · [Earlier controls and source links](CORNERS.md#matched-native-tests)

On the eight extra columns a check for a narrowing outline raises the previous 40,312,150 to 40,672,461, passing Wide by 129,465. Wide makes 521,630 wrong additions on the 110-column panel. Combined counts come from [Wierenga's reports](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles). We used the [Bands](https://github.com/ckchmod/pherc1667-bands) wide rule locally. At the six boundary columns Context recovers 219,648 complete axial profiles with zero false completions (Refined 215,552, Combined 111,616). It still leaves two of the hardest columns entirely blank.

On the [real gaps](results/context-traces.csv), complete axial profiles rise from 32,764 to **32,806** of 35,149 and complete surface-normal profiles from 33,022 to **33,029**. Combined reports 32,638 and 32,620. These measure coverage. All three reach 35,149 on matched intact rows in both directions. At columns [6178,6370) in [the nine-row strip](results/context-strip.csv), Context and Refined tie at 1,560 normal profiles (928 using nine distinct addresses). [Intact strip](results/context-control.csv)

## Where would the rule make mistakes?

During development an early version expanded the mask on a strong jump between outlines. At three blank preview cells the native check found 95,877 wrong additions. We removed this path. The next version still filled 49 previously untouched preview cells where the average donor exceeded the masked preview by over ten. We read the native planes at all 49. Forty-three contained errors.

| On those 49 selected cells | Proposed cells | Correct bytes | Wrong bytes |
|---|---:|---:|---:|
| Without neighbourhood check | 49 | 708,325 | 432,761 |
| Context | 0 | 0 | 0 |

The [guard](results/context-review.csv) rejects all 49. This test informed the design. On [23 whole simulated gaps](results/context-preview.csv) Context newly touches 32,020 preview cells and drops 931. No new touches trigger this alert. Of 6,845,063 touched cells, 1,326 still trigger it, including partially selected cells. There are 195 contacts with an empty masked cell and positive donor. These observations warrant review. The native error counts below apply only to the sites checked.

| Nine-plane sites | Count | Refined exact / wrong | Context exact / wrong |
|---|---:|---:|---:|
| [Earlier panels, fine scan](results/context-panels.csv) | 728 | 33,824,678 / 3,455 | 36,426,213 / 0 |
| [Development selection](results/context-sites.csv) | 120 | 3,461,239 / 0 | 8,473,226 / 0 |
| [Separate XY selection](results/context-repeat.csv) | 117 | 5,660,829 / 0 | 11,272,973 / 0 |

The [first list](results/context-plan.csv) was frozen with the early expansion rule. After fixing the neighbourhood check, we chose [a second list](results/context-check.csv) before requesting any native planes from it. Each list prioritizes large changes at up to ten XY tiles per interval. The second excludes the first and both exclude the earlier panels. These locations share heights in one scan. The sample favours places where Context can add signal. We replayed both lists for the narrowing-outline change. An early variant raised three new preview alerts. After increasing the required clearance, a native site on the 728-panel check still had 2,495 wrong additions. Checking the intensity range excluded that site. All these panels have now been used in development.

## Implementation and checks

[Training](rim_context.py) uses 97 windows outside the reserved slabs, real bands and additional boundary intervals. The forest predates the six boundary cases. The 2D encoder receives seven donor planes, the two endpoint intensities and deficits, signed clearance on either side and position in the interval. It estimates mask loss in the centre, in a 3 × 3 × 3 neighbourhood and as a fraction of the intensity range. Inference uses the neighbourhood logit. Two CPU fits on the same installation produced identical parameter archives.

Near an endpoint (first five layers), require a logit below −4. For a stable outline with over five cells of shared clearance, allow −3. The eight cells touching an accepted corner need tree scores below −3. At least one test must hold throughout the surrounding 27 cells, tree scores below −4.5 or neighbourhood logits below −3.5. Outside the common core discard rim proposals with logits at or above −2.5. No hidden masked planes enter these decisions.

A second path handles a narrowing outline. Require more than five cells of clearance at both ends and more than eight on average. The two masked endpoints and the central donor value must span at most eight levels of the 8-bit preview. Require a tree score below −5.5, a maximum below −3.5 across the 27 neighbours including the centre, and a logit below −3. The eight-cell check still applies. Pass `interior=False` to `extend` to turn off this path.

```sh
python -m unittest discover
python verify.py native.csv --cache cache --context local.npz
python boundary.py boundary.csv --cache cache --context local.npz
python traces.py lines --cache cache --profiles --context local.npz
python ribbon.py strip --cache cache --context local.npz
python ribbon.py control --cache cache --control --context local.npz
python context_score.py prior local.npz panels.csv --cache cache
python context_score.py new local.npz sites.csv --cache cache --plan results/context-plan.csv
python context_score.py choose local.npz repeat-plan.csv --cache cache --plan results/context-plan.csv
python context_score.py new local.npz repeat.csv --cache cache --plan results/context-check.csv
python context_score.py preview local.npz preview.csv --cache cache
python review_cells.py local.npz review.csv --cache cache
```

Use fresh output paths. The result files retain only Refined and Context rows where multiple modes are scored. Training and network inference can vary with the numerical libraries. Reuse the published lists for comparisons.
