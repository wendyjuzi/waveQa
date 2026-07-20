# WaveQA

WaveQA is a benchmark scaffold for perioperative visual diagnosis. Its core task is:

- anesthesia event diagnosis: synchronized waveform/trend images to an auditable diagnosis JSON;

- monitor parameter extraction: values, units, alarm limits, and device state;
- physiologic waveform and trend understanding: ECG, ABP, Pleth, and EtCO2;
- visual grounding: monitor regions and TEE anatomy/pathology;
- structured descriptions of TEE, chest radiographs, and ECG images.

The diagnosis target includes the primary event, severity, certainty, visible evidence,
differential diagnoses, likely causes, urgency, and recommended actions. Post-index
interventions and outcomes are stored only in a separate audit section and are never
used as automatic decision labels.

The current anesthesia diagnosis track uses guideline/manual-retrieval-assisted Qwen-VL
auto-annotation. These labels are explicitly recorded as weak pseudo-labels, with model,
prompt, document version, section, and reference IDs preserved in provenance.

The repository currently contains one source collection under `Anes_Dataset/`.
Those images are rendered five-minute numeric trends, not raw high-frequency
waveforms or bedside-monitor screenshots. The current adapter therefore creates
only a silver-label `parameter_extraction` subset. It does not claim ECG/ABP/
Pleth/EtCO2 morphology, alarm-screen grounding, TEE, or chest-radiograph coverage.

## Quick start

Use Python 3.10 or newer:

```powershell
python -m pip install -e .
waveqa audit --dataset-root Anes_Dataset --output artifacts/data_audit.json
waveqa build-vitaldb --dataset-root Anes_Dataset --output artifacts/vitaldb.jsonl
waveqa export-sft --manifest artifacts/vitaldb.jsonl --output artifacts/qwen_sft.jsonl
```

Run a server-backed baseline after starting an OpenAI-compatible Qwen-VL server:

```powershell
$env:WAVEQA_API_KEY = "EMPTY"
waveqa infer --manifest artifacts/vitaldb.jsonl --output artifacts/predictions.jsonl `
  --backend openai --base-url http://server:8000/v1 --model qwen-vl --split test
waveqa evaluate --manifest artifacts/vitaldb.jsonl --predictions artifacts/predictions.jsonl
```

See [the anesthesia diagnosis benchmark](docs/ANESTHESIA_DIAGNOSIS_BENCHMARK.md),
[technical route](docs/TECHNICAL_ROUTE.md), [annotation guide](docs/ANNOTATION_GUIDE.md),
[deployment guide](docs/DEPLOYMENT.md), and [literature notes](docs/LITERATURE.md).

Build categorized VitalDB catalogs and fetch the expert arrhythmia annotations:

```powershell
waveqa list-data-categories
waveqa pull-data --category all --output-root data --metadata-only
```

See [the categorized data pull guide](docs/DATA_PULL.md) before downloading raw
cases or the large PulseDB_Vital bundle.

Raw ECG/ABP/Pleth/EtCO2 data remain a single-Qwen workflow: render synchronized
short/context waveform views and a numeric trend view, then pass all images to the
same Qwen-VL backend. The waveform renderer is deterministic preprocessing, not a
second model path.
