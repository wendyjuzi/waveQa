from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from waveqa.annotation import promote_auto_annotations
from waveqa.datasets.vitaldb_snapshot import audit_vitaldb, build_vitaldb_manifest
from waveqa.datasets.vitaldb_download import category_records, pull_benchmark_data
from waveqa.evaluate import evaluate_records
from waveqa.io import read_jsonl, write_jsonl
from waveqa.models import HFQwenVLBackend, OpenAICompatibleBackend
from waveqa.schema import BenchmarkSample, PredictionRecord
from waveqa.sft import to_qwen_sft_record
from waveqa.split import assert_no_patient_leakage


def _json_dump(payload: dict, path: str | None = None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
    print(text)


def command_audit(args: argparse.Namespace) -> int:
    _json_dump(audit_vitaldb(args.dataset_root), args.output)
    return 0


def command_build_vitaldb(args: argparse.Namespace) -> int:
    samples = build_vitaldb_manifest(args.dataset_root, args.hashes, args.salt)
    assert_no_patient_leakage(samples)
    write_jsonl(args.output, samples)
    print(json.dumps({"output": args.output, "samples": len(samples)}, ensure_ascii=False))
    return 0


def command_list_data_categories(args: argparse.Namespace) -> int:
    _json_dump({"categories": category_records()}, args.output)
    return 0


def command_pull_data(args: argparse.Namespace) -> int:
    limit = None if args.all_cases else args.limit_cases
    result = pull_benchmark_data(
        args.output_root,
        args.category,
        limit_cases=limit,
        metadata_only=args.metadata_only,
        include_large=args.include_large,
        timeout=args.timeout,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def command_export_sft(args: argparse.Namespace) -> int:
    samples = list(read_jsonl(args.manifest, BenchmarkSample))
    selected = [sample for sample in samples if args.split is None or sample.split == args.split]
    records = [to_qwen_sft_record(sample, args.media_root) for sample in selected]
    write_jsonl(args.output, records)
    print(json.dumps({"output": args.output, "samples": len(records)}, ensure_ascii=False))
    return 0


def command_promote_annotations(args: argparse.Namespace) -> int:
    samples = list(read_jsonl(args.manifest, BenchmarkSample))
    predictions = list(read_jsonl(args.predictions, PredictionRecord))
    promoted, stats = promote_auto_annotations(
        samples,
        predictions,
        prompt_version=args.prompt_version,
    )
    write_jsonl(args.output, promoted)
    print(json.dumps({"output": args.output, **stats}, ensure_ascii=False))
    return 0 if stats["missing"] == 0 and stats["invalid"] == 0 else 2


def command_infer(args: argparse.Namespace) -> int:
    samples = list(read_jsonl(args.manifest, BenchmarkSample))
    selected = [sample for sample in samples if args.split is None or sample.split == args.split]
    if args.limit is not None:
        selected = selected[: args.limit]
    if args.backend == "openai":
        backend = OpenAICompatibleBackend(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            media_root=args.media_root,
            timeout_sec=args.timeout,
            max_tokens=args.max_tokens,
        )
    else:
        backend = HFQwenVLBackend(
            model_name_or_path=args.model,
            media_root=args.media_root,
            max_new_tokens=args.max_tokens,
        )
    predictions = []
    for index, sample in enumerate(selected, 1):
        record = backend.predict(sample)
        predictions.append(record)
        state = "ok" if record.error is None else "error"
        print(f"[{index}/{len(selected)}] {sample.sample_id}: {state}", file=sys.stderr)
    write_jsonl(args.output, predictions)
    return 0 if all(record.error is None for record in predictions) else 2


def command_evaluate(args: argparse.Namespace) -> int:
    samples = list(read_jsonl(args.manifest, BenchmarkSample))
    if args.split:
        samples = [sample for sample in samples if sample.split == args.split]
    predictions = list(read_jsonl(args.predictions, PredictionRecord))
    metrics = evaluate_records(
        samples,
        predictions,
        abs_tol=args.abs_tol,
        rel_tol=args.rel_tol,
        iou_threshold=args.iou_threshold,
    )
    _json_dump(metrics, args.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="waveqa")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="audit the current VitalDB-derived assets")
    audit.add_argument("--dataset-root", default="Anes_Dataset")
    audit.add_argument("--output")
    audit.set_defaults(func=command_audit)

    build = subparsers.add_parser("build-vitaldb", help="build a patient-split benchmark manifest")
    build.add_argument("--dataset-root", default="Anes_Dataset")
    build.add_argument("--output", required=True)
    build.add_argument("--salt", default="waveqa-v1")
    build.add_argument("--hashes", action="store_true")
    build.set_defaults(func=command_build_vitaldb)

    categories = subparsers.add_parser(
        "list-data-categories", help="list categorized VitalDB benchmark sources"
    )
    categories.add_argument("--output")
    categories.set_defaults(func=command_list_data_categories)

    pull = subparsers.add_parser(
        "pull-data", help="pull categorized VitalDB and derivative benchmark data"
    )
    pull.add_argument(
        "--category",
        action="append",
        default=[],
        help="category name; repeat for multiple categories or use 'all'",
    )
    pull.add_argument("--output-root", default="data")
    limit_group = pull.add_mutually_exclusive_group()
    limit_group.add_argument("--limit-cases", type=int, default=5)
    limit_group.add_argument("--all-cases", action="store_true")
    pull.add_argument(
        "--metadata-only",
        action="store_true",
        help="build catalogs and fetch small expert annotations without raw case files",
    )
    pull.add_argument(
        "--include-large",
        action="store_true",
        help="allow the multi-part PulseDB_Vital download",
    )
    pull.add_argument("--timeout", type=float, default=120)
    pull.set_defaults(func=command_pull_data)

    sft = subparsers.add_parser("export-sft", help="export Qwen-VL chat-format SFT JSONL")
    sft.add_argument("--manifest", required=True)
    sft.add_argument("--output", required=True)
    sft.add_argument("--media-root", default=".")
    sft.add_argument("--split", choices=["train", "validation", "test"], default="train")
    sft.set_defaults(func=command_export_sft)

    promote = subparsers.add_parser(
        "promote-annotations",
        help="promote Qwen predictions to explicitly weak guideline-assisted labels",
    )
    promote.add_argument("--manifest", required=True)
    promote.add_argument("--predictions", required=True)
    promote.add_argument("--output", required=True)
    promote.add_argument("--prompt-version", default="anesthesia-diagnosis-v1")
    promote.set_defaults(func=command_promote_annotations)

    infer = subparsers.add_parser("infer", help="run a Qwen-VL baseline")
    infer.add_argument("--manifest", required=True)
    infer.add_argument("--output", required=True)
    infer.add_argument("--backend", choices=["openai", "hf"], default="openai")
    infer.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    infer.add_argument("--api-key")
    infer.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    infer.add_argument("--media-root", default=".")
    infer.add_argument("--split", choices=["train", "validation", "test"], default="test")
    infer.add_argument("--limit", type=int)
    infer.add_argument("--timeout", type=float, default=120)
    infer.add_argument("--max-tokens", type=int, default=1024)
    infer.set_defaults(func=command_infer)

    evaluate = subparsers.add_parser("evaluate", help="score structured predictions")
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--output")
    evaluate.add_argument("--split", choices=["train", "validation", "test"], default="test")
    evaluate.add_argument("--abs-tol", type=float, default=1.0)
    evaluate.add_argument("--rel-tol", type=float, default=0.02)
    evaluate.add_argument("--iou-threshold", type=float, default=0.5)
    evaluate.set_defaults(func=command_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
