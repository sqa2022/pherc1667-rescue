# A shorter read for surface profiles

The six midpoint rows contain 35,149 sites. For each site read nine axial and nine surface-normal samples. Read nearby sites together even when they come from different traces. The result is a private Zarr tree with XYZ, normals, native coordinates, intensities, support codes and active flags.

```sh
python sparse_profiles.py bundle --cache cache --context local.npz --limit 1
```

Use the [local fit](CONTEXT.md) for the measured coverage. Omit `--context` for Refined. Choose a fresh output directory. Add `--verify` to fetch full native strips and compare CT and active flags at every slot. This extra traffic is excluded from the printed budget. Once populated, use the same arguments with a new output name and `--offline` to check the cache.

## How much does each setting request?

[Component counts](results/profile-requests.csv) · [Combined and Quick](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles/blob/main/QUICK.md) · [Coverage](results/context-traces.csv)

| Six rows | Logical reads | Body bytes | Complete axial + normal |
|---|---:|---:|---:|
| Combined, published | 7,026 | 766,255,604 | 65,258 |
| Quick, published | 2,550 | 391,520,756 | 65,258 |
| Context, limit 1 | 1,505 | 280,850,254 | 65,835 |
| Context, limit 2 | 1,814 | 275,024,558 | 65,835 |
| Context, limit 4 | 2,428 | 263,515,838 | 65,835 |

These are request budgets from replay on archived CT ranges. The table follows the Quick convention of counting the same 30 reads and 2,534,622 bytes for the source VCPS in each row. The command prints actual logical range counts including its own VCPS reads, with different header sizes. Neither column estimates elapsed network time. Request counts include absent masked chunks with zero payload. Metadata, training a model, cache writes and retries are excluded.

Both readers apply their own support rules. The slot-by-slot test compares the reduced reads to full-strip sampling with **our own** rule. At all three limits, the CT byte and active flag matched in all 632,682 slots. In a separate replay on the intact control rows at limit 1 all 70,298 profiles were complete, with zero positive-byte errors and zero false active flags.

## Why it works

[The reader](sparse_profiles.py) fetches the two masked outline planes plus the intervening donor preview. It groups the admitted positions by native chunk. Each requested voxel also needs the other values in its 8 × 8 support tile. The interval runs from the first sample of the first row to the end of the eighth row. Adjacent intervals can overlap. Starting with one request, split at the largest gaps of at least 4,096 unused samples until the limit is reached.

The reader checks the full masked XY planes at the requested depths and stops on unexpected signal. A zero CT value can still have an active tile. A skipped tile has no support. For a full volume, a changed archive or positions outside these bands, use the [overlay](README.md).
