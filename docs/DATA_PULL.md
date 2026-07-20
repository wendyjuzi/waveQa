# Categorized data pull

WaveQA stores each raw VitalDB case once under `data/raw/vitaldb/cases/` and
stores task-specific indexes under `data/catalog/<category>/`. This avoids
duplicating a case that appears in several benchmark categories.

`data/catalog_summary.json` is the persistent source inventory. A bounded pull
does not shrink the full category catalogs; `data/pull_summary.json` records
only the most recent pull operation.

List the available categories:

```powershell
waveqa list-data-categories
```

Fetch the official indexes and the small VitalDB Arrhythmia annotation package,
then build every category catalog without downloading raw case files:

```powershell
waveqa pull-data --category all --output-root data --metadata-only
```

Download a bounded server-side pilot:

```bash
waveqa pull-data \
  --category ecg_arrhythmia \
  --category multimodal_core \
  --category capnography \
  --output-root /data/waveqa \
  --limit-cases 20
```

Resume a full category pull by running the same command again with
`--all-cases`. Incomplete files use a `.part` suffix and HTTP range requests.

```bash
waveqa pull-data \
  --category ecg_arrhythmia \
  --output-root /data/waveqa \
  --all-cases
```

PulseDB_Vital is a large ten-part download and is never pulled unless
`--include-large` is explicitly supplied:

```bash
waveqa pull-data \
  --category pulsedb_vital \
  --output-root /data/waveqa \
  --include-large
```

The raw `.vital` files are source data, not Qwen inputs. Extract the selected
tracks, render deterministic short/long waveform images, and pass those images
to the same Qwen-VL backend.
