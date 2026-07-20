from __future__ import annotations

import csv
import gzip
import io
import json
import shutil
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal

VITALDB_API = "https://api.vitaldb.net"
VITALDB_VERSION = "1.0.1"
ARRHYTHMIA_ZIP_URL = (
    "https://physionet.org/content/vitaldb-arrhythmia/get-zip/1.0.0/"
)


@dataclass(frozen=True)
class CategorySpec:
    name: str
    source: Literal["vitaldb", "vitaldb_arrhythmia", "pulsedb_vital"]
    description: str
    tasks: tuple[str, ...]
    tracks: tuple[str, ...] = ()
    required_all: tuple[str, ...] = ()
    required_any: tuple[str, ...] = ()
    priority: str = "P2"
    large_download: bool = False


CATEGORIES: dict[str, CategorySpec] = {
    "ecg_arrhythmia": CategorySpec(
        name="ecg_arrhythmia",
        source="vitaldb_arrhythmia",
        description="Expert-validated beat, rhythm, and signal-quality ECG labels.",
        tasks=("waveform_classification", "visual_grounding", "visual_description"),
        tracks=("SNUADC/ECG_II", "SNUADC/ECG_V5", "Solar8000/HR"),
        required_all=("SNUADC/ECG_II",),
        priority="P0",
    ),
    "multimodal_core": CategorySpec(
        name="multimodal_core",
        source="vitaldb",
        description="Time-aligned ECG, arterial pressure, pleth, and capnogram cases.",
        tasks=("multi_waveform_understanding", "cross_signal_consistency"),
        tracks=(
            "SNUADC/ECG_II",
            "SNUADC/ART",
            "SNUADC/PLETH",
            "Primus/CO2",
            "Solar8000/HR",
            "Solar8000/ART_SBP",
            "Solar8000/ART_MBP",
            "Solar8000/ART_DBP",
            "Solar8000/PLETH_SPO2",
            "Primus/ETCO2",
        ),
        required_all=(
            "SNUADC/ECG_II",
            "SNUADC/ART",
            "SNUADC/PLETH",
            "Primus/CO2",
        ),
        priority="P0",
    ),
    "ecg": CategorySpec(
        name="ecg",
        source="vitaldb",
        description="Intraoperative lead II/V5 ECG and monitor-derived ECG parameters.",
        tasks=("waveform_classification", "morphology", "visual_description"),
        tracks=(
            "SNUADC/ECG_II",
            "SNUADC/ECG_V5",
            "Solar8000/HR",
            "Solar8000/ST_I",
            "Solar8000/ST_II",
            "Solar8000/ST_III",
        ),
        required_all=("SNUADC/ECG_II",),
        priority="P1",
    ),
    "abp": CategorySpec(
        name="abp",
        source="vitaldb",
        description="Arterial pressure waveform and synchronized SBP/MBP/DBP values.",
        tasks=("waveform_classification", "parameter_extraction", "artifact_detection"),
        tracks=(
            "SNUADC/ART",
            "Solar8000/ART_SBP",
            "Solar8000/ART_MBP",
            "Solar8000/ART_DBP",
        ),
        required_all=("SNUADC/ART",),
        priority="P1",
    ),
    "pleth": CategorySpec(
        name="pleth",
        source="vitaldb",
        description="Photoplethysmogram with pulse rate and oxygen saturation.",
        tasks=("waveform_classification", "parameter_extraction", "signal_quality"),
        tracks=("SNUADC/PLETH", "Solar8000/PLETH_HR", "Solar8000/PLETH_SPO2"),
        required_all=("SNUADC/PLETH",),
        priority="P1",
    ),
    "capnography": CategorySpec(
        name="capnography",
        source="vitaldb",
        description="CO2 waveform with EtCO2, inspired CO2, and respiratory rate.",
        tasks=("waveform_classification", "parameter_extraction", "morphology"),
        tracks=(
            "Primus/CO2",
            "Primus/ETCO2",
            "Primus/INCO2",
            "Primus/RR_CO2",
            "Solar8000/ETCO2",
            "Solar8000/RR_CO2",
        ),
        required_all=("Primus/CO2",),
        priority="P1",
    ),
    "ventilation": CategorySpec(
        name="ventilation",
        source="vitaldb",
        description="Airway pressure waveform and ventilator settings/measurements.",
        tasks=("waveform_classification", "parameter_extraction", "monitor_panel"),
        tracks=(
            "Primus/AWP",
            "Primus/MAWP_MBAR",
            "Primus/PEEP_MBAR",
            "Primus/PIP_MBAR",
            "Primus/PPLAT_MBAR",
            "Primus/MV",
            "Primus/TV",
            "Primus/SET_FIO2",
            "Primus/SET_RR_IPPV",
            "Primus/SET_TV_L",
            "Primus/VENT_LEAK",
        ),
        required_all=("Primus/AWP",),
        priority="P2",
    ),
    "bis_eeg": CategorySpec(
        name="bis_eeg",
        source="vitaldb",
        description="Raw BIS EEG channels and depth/signal-quality parameters.",
        tasks=("waveform_classification", "parameter_extraction", "signal_quality"),
        tracks=(
            "BIS/EEG1_WAV",
            "BIS/EEG2_WAV",
            "BIS/BIS",
            "BIS/SQI",
            "BIS/EMG",
            "BIS/SR",
            "BIS/SEF",
            "BIS/TOTPOW",
        ),
        required_all=("BIS/EEG1_WAV",),
        priority="P2",
    ),
    "cvp": CategorySpec(
        name="cvp",
        source="vitaldb",
        description="Central venous pressure waveform and numeric CVP.",
        tasks=("waveform_classification", "parameter_extraction", "morphology"),
        tracks=("SNUADC/CVP", "Solar8000/CVP"),
        required_all=("SNUADC/CVP",),
        priority="P2",
    ),
    "advanced_hemodynamics": CategorySpec(
        name="advanced_hemodynamics",
        source="vitaldb",
        description="EV1000/Vigileo cardiac output and stroke-volume parameters.",
        tasks=("parameter_extraction", "monitor_panel"),
        tracks=(
            "EV1000/CO",
            "EV1000/CI",
            "EV1000/SV",
            "EV1000/SVI",
            "EV1000/SVV",
            "EV1000/SVR",
            "EV1000/SVRI",
            "Vigileo/CO",
            "Vigileo/CI",
            "Vigileo/SV",
            "Vigileo/SVI",
            "Vigileo/SVV",
            "Vigileo/SVR",
            "Vigileo/SVRI",
        ),
        required_any=("EV1000/CO", "Vigileo/CO"),
        priority="P3",
    ),
    "infusion": CategorySpec(
        name="infusion",
        source="vitaldb",
        description="Propofol and remifentanil pump rates, volumes, and effect-site levels.",
        tasks=("parameter_extraction", "device_state", "monitor_panel"),
        tracks=(
            "Orchestra/PPF20_RATE",
            "Orchestra/PPF20_VOL",
            "Orchestra/PPF20_CE",
            "Orchestra/PPF20_CP",
            "Orchestra/PPF20_CT",
            "Orchestra/RFTN20_RATE",
            "Orchestra/RFTN20_VOL",
            "Orchestra/RFTN20_CE",
            "Orchestra/RFTN20_CP",
            "Orchestra/RFTN20_CT",
            "Orchestra/RFTN50_RATE",
            "Orchestra/RFTN50_VOL",
            "Orchestra/RFTN50_CE",
            "Orchestra/RFTN50_CP",
            "Orchestra/RFTN50_CT",
        ),
        required_any=(
            "Orchestra/PPF20_RATE",
            "Orchestra/RFTN20_RATE",
            "Orchestra/RFTN50_RATE",
        ),
        priority="P3",
    ),
    "monitor_parameters": CategorySpec(
        name="monitor_parameters",
        source="vitaldb",
        description="Core numeric monitor values for controlled screen rendering.",
        tasks=("parameter_extraction", "visual_grounding", "alarm_rendering"),
        tracks=(
            "Solar8000/HR",
            "Solar8000/NIBP_SBP",
            "Solar8000/NIBP_MBP",
            "Solar8000/NIBP_DBP",
            "Solar8000/PLETH_SPO2",
            "Solar8000/ETCO2",
            "Solar8000/BT",
        ),
        required_all=(
            "Solar8000/HR",
            "Solar8000/NIBP_MBP",
            "Solar8000/PLETH_SPO2",
        ),
        priority="P1",
    ),
    "pulsedb_vital": CategorySpec(
        name="pulsedb_vital",
        source="pulsedb_vital",
        description="Cleaned aligned 10-second ECG/PPG/ABP segments from VitalDB.",
        tasks=("cross_signal_consistency", "blood_pressure_estimation", "signal_quality"),
        priority="P1",
        large_download=True,
    ),
}


PULSEDB_VITAL_PARTS = (
    ("PulseDB_Vital.zip.001", "https://rutgers.box.com/shared/static/vtxoksmn7emeaxypb2prywgwscuefoqa.001"),
    ("PulseDB_Vital.zip.002", "https://rutgers.box.com/shared/static/euzkek7c3xoy62jisheuxqar7z5y8xig.002"),
    ("PulseDB_Vital.zip.003", "https://rutgers.box.com/shared/static/49lngo0benxfjw193jnqz9tctlyb3qam.003"),
    ("PulseDB_Vital.zip.004", "https://rutgers.box.com/shared/static/jf4fwgkmhry20mf5tcg9t0wxvky64um0.004"),
    ("PulseDB_Vital.zip.005", "https://rutgers.box.com/shared/static/2lgxysbskfuapsaan4jypvmm8316fdkc.005"),
    ("PulseDB_Vital.zip.006", "https://rutgers.box.com/shared/static/x27ktb4qsx43razwo4tjmxq9v1ro0x3y.006"),
    ("PulseDB_Vital.zip.007", "https://rutgers.box.com/shared/static/q0t36fikgf3pimhvnerwwnovfr0umtp8.007"),
    ("PulseDB_Vital.zip.008", "https://rutgers.box.com/shared/static/ihckx2g0f981g5yz2x8v5rgwndl6yebw.008"),
    ("PulseDB_Vital.zip.009", "https://rutgers.box.com/shared/static/y8j14h8tvi5b3du8nap9dnura1omfrk6.009"),
    ("PulseDB_Vital.zip.010", "https://rutgers.box.com/shared/static/fu0m9tx33jkxywq32shh0g8dg3not15u.010"),
)


def category_records() -> list[dict]:
    return [asdict(CATEGORIES[name]) for name in sorted(CATEGORIES)]


def _download_file(url: str, target: Path, timeout: float) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size:
        return "existing"
    partial = target.with_name(target.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "WaveQA/0.1"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        append = offset > 0 and getattr(response, "status", None) == 206
        with partial.open("ab" if append else "wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
    partial.replace(target)
    return "downloaded"


def _fetch_csv(url: str, cache_path: Path, timeout: float) -> list[dict[str, str]]:
    _download_file(url, cache_path, timeout)
    content = cache_path.read_bytes()
    if content.startswith(b"\x1f\x8b"):
        content = gzip.decompress(content)
        cache_path.write_bytes(content)
    text = content.decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text, newline="")))


def _track_index(rows: Iterable[dict[str, str]]) -> dict[int, set[str]]:
    result: dict[int, set[str]] = {}
    for row in rows:
        result.setdefault(int(row["caseid"]), set()).add(row["tname"])
    return result


def _matching_cases(spec: CategorySpec, index: dict[int, set[str]]) -> list[int]:
    matched = []
    for caseid, available in index.items():
        if spec.required_all and not set(spec.required_all).issubset(available):
            continue
        if spec.required_any and not set(spec.required_any).intersection(available):
            continue
        matched.append(caseid)
    return sorted(matched)


def _safe_extract_zip(source: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(source) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"unsafe zip member: {member.filename}")
        archive.extractall(destination)


def _arrhythmia_caseids(root: Path) -> list[int]:
    metadata = next(root.rglob("metadata.csv"), None)
    if metadata is None:
        raise FileNotFoundError("VitalDB Arrhythmia metadata.csv was not found after extraction")
    with metadata.open("r", encoding="utf-8-sig", newline="") as handle:
        return sorted({int(row["case_id"]) for row in csv.DictReader(handle)})


def _write_catalog(
    output_root: Path,
    spec: CategorySpec,
    caseids: list[int],
    index: dict[int, set[str]],
) -> Path:
    catalog_dir = output_root / "catalog" / spec.name
    catalog_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for caseid in caseids:
        available = index.get(caseid, set())
        rows.append(
            {
                "caseid": caseid,
                "raw_file": f"raw/vitaldb/cases/{caseid}.vital",
                "selected_tracks": [track for track in spec.tracks if track in available],
            }
        )
    payload = {"category": asdict(spec), "case_count": len(rows), "cases": rows}
    target = catalog_dir / "catalog.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def _normalize_categories(requested: Iterable[str]) -> list[str]:
    names = list(dict.fromkeys(requested))
    if not names:
        names = ["ecg_arrhythmia", "multimodal_core"]
    if "all" in names:
        names = sorted(CATEGORIES)
    unknown = sorted(set(names) - set(CATEGORIES))
    if unknown:
        raise ValueError(f"unknown data categories: {', '.join(unknown)}")
    return names


def pull_benchmark_data(
    output_root: str | Path,
    categories: Iterable[str],
    *,
    limit_cases: int | None = 5,
    metadata_only: bool = False,
    include_large: bool = False,
    timeout: float = 120,
) -> dict:
    output_label = Path(output_root).as_posix()
    root = Path(output_root).resolve()
    names = _normalize_categories(categories)
    metadata_dir = root / "metadata" / "vitaldb"
    track_rows = _fetch_csv(f"{VITALDB_API}/trks", metadata_dir / "trks.csv", timeout)
    case_rows = _fetch_csv(f"{VITALDB_API}/cases", metadata_dir / "cases.csv", timeout)
    index = _track_index(track_rows)
    summary: dict = {
        "output_root": output_label,
        "official_cases": len(case_rows),
        "official_tracks": len(track_rows),
        "metadata_only": metadata_only,
        "categories": {},
    }
    raw_caseids: set[int] = set()

    for name in names:
        spec = CATEGORIES[name]
        status: dict = {"source": spec.source, "priority": spec.priority}
        if spec.source == "pulsedb_vital":
            source_dir = root / "external" / "pulsedb_vital"
            source_dir.mkdir(parents=True, exist_ok=True)
            (source_dir / "source.json").write_text(
                json.dumps(
                    {
                        "repository": "https://github.com/pulselabteam/PulseDB",
                        "version": "v2_0",
                        "license": "CC BY-NC-SA 4.0 for PulseDB_Vital",
                        "parts": [{"filename": filename, "url": url} for filename, url in PULSEDB_VITAL_PARTS],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            if metadata_only or not include_large:
                status.update({"state": "deferred_large_download", "parts": len(PULSEDB_VITAL_PARTS)})
            else:
                states = {}
                for filename, url in PULSEDB_VITAL_PARTS:
                    states[filename] = _download_file(url, source_dir / "parts" / filename, timeout)
                status.update({"state": "ready", "files": states})
            summary["categories"][name] = status
            continue

        if spec.source == "vitaldb_arrhythmia":
            annotation_dir = root / "external" / "vitaldb_arrhythmia" / "1.0.0"
            archive = annotation_dir / "vitaldb-arrhythmia-1.0.0.zip"
            annotation_state = _download_file(ARRHYTHMIA_ZIP_URL, archive, timeout)
            extracted = annotation_dir / "extracted"
            if not extracted.exists() or next(extracted.rglob("metadata.csv"), None) is None:
                extracted.mkdir(parents=True, exist_ok=True)
                _safe_extract_zip(archive, extracted)
            candidates = _arrhythmia_caseids(extracted)
            status["annotation_archive"] = archive.relative_to(root).as_posix()
            status["annotation_state"] = annotation_state
        else:
            candidates = _matching_cases(spec, index)

        selected = candidates if limit_cases is None else candidates[: max(0, limit_cases)]
        catalog = _write_catalog(root, spec, candidates, index)
        status.update(
            {
                "available_cases": len(candidates),
                "selected_cases": len(selected),
                "catalog": catalog.relative_to(root).as_posix(),
            }
        )
        if not metadata_only:
            raw_caseids.update(selected)
        summary["categories"][name] = status

    downloads = {}
    for caseid in sorted(raw_caseids):
        url = f"{VITALDB_API}/{VITALDB_VERSION}/{caseid}.vital"
        target = root / "raw" / "vitaldb" / "cases" / f"{caseid}.vital"
        downloads[str(caseid)] = _download_file(url, target, timeout)
    summary["raw_case_downloads"] = downloads
    catalog_summary_path = root / "catalog_summary.json"
    if catalog_summary_path.exists():
        catalog_summary = json.loads(catalog_summary_path.read_text(encoding="utf-8"))
    else:
        catalog_summary = {"categories": {}}
    catalog_summary.update(
        {
            "official_cases": len(case_rows),
            "official_tracks": len(track_rows),
            "source_version": VITALDB_VERSION,
        }
    )
    for name, status in summary["categories"].items():
        catalog_summary["categories"][name] = {
            key: value
            for key, value in status.items()
            if key not in {"selected_cases", "annotation_state", "files"}
        }
    catalog_summary_path.write_text(
        json.dumps(catalog_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary_path = root / "pull_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary["summary_path"] = (Path(output_label) / "pull_summary.json").as_posix()
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary
