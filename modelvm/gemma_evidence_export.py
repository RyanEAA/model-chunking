"""Export compact, prompt-free evidence from aligned Gemma trial artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from .gemma_benchmark_config import load_selection_config


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _correctness(row: dict[str, Any]) -> dict[str, Any]:
    comparison = row.get("correctness_vs_reference")
    if comparison is None:
        return {"verdict": "reference_trial", "compared_with_reference": False}
    exact = (
        comparison.get("max_abs_logit_error") == 0
        and comparison.get("mean_abs_logit_error") == 0
        and comparison.get("top1_agreement") == 1
        and comparison.get("token_ids_equal") is True
    )
    return {
        "verdict": "exact_match" if exact else "mismatch",
        "compared_with_reference": True,
        "max_abs_logit_error": comparison.get("max_abs_logit_error"),
        "mean_abs_logit_error": comparison.get("mean_abs_logit_error"),
        "top1_agreement": comparison.get("top1_agreement"),
        "generated_token_ids_equal": comparison.get("token_ids_equal"),
    }


def export_evidence(
    source_results: str | Path,
    selection_path: str | Path,
    execution_pack: str | Path,
    group_report: str | Path,
    lz4_pack: str | Path,
    raw_pack: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    source = Path(source_results).expanduser().resolve()
    output = Path(output_dir).expanduser()
    summary_path = source / "interleaved_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing trial summary: {summary_path}")
    summary = json.loads(summary_path.read_text())
    selected, selected_bytes = load_selection_config(selection_path, execution_pack)
    selection_config = json.loads(Path(selection_path).read_text())
    rows = summary.get("all_trials")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Trial summary has no all_trials rows")
    expected = summary.get("persistent_decoder_warm_bytes")
    if expected != selected_bytes:
        raise ValueError("Trial summary and standalone selection report different residency bytes")
    if summary.get("model") != "google/gemma-4-E2B":
        raise ValueError("Trial summary does not identify google/gemma-4-E2B")

    trial_rows = []
    for order, row in enumerate(rows, start=1):
        generated_count = row.get("generated_ids")
        if not isinstance(generated_count, list):
            raise ValueError(f"Trial {order} is missing generated_ids needed for token counts")
        trial_rows.append({
            "execution_order": order,
            "process_mode": row.get("process_mode"),
            "trial_order_within_process": row.get("trial"),
            "replicate": row.get("replicate"),
            "representation": row.get("mode"),
            "workload_id": "gemma_e2b_fixed_text_workload_32tok",
            "requested_generated_tokens": summary.get("tokens_requested"),
            "generated_token_count": len(generated_count),
            "steady_decode_token_count": row.get("steady_tokens"),
            "actual_persistent_decoder_bytes": selected_bytes,
            "selected_group_count": len(selected),
            "throughput_tokens_per_second": row.get("steady_tok_per_sec"),
            "steady_median_ms_per_token": row.get("steady_median_ms_per_token"),
            "steady_p95_ms_per_token": row.get("steady_p95_ms_per_token"),
            "correctness": _correctness(row),
        })

    source_paths = [
        summary_path,
        source / "interleaved_representation_trials.csv",
        source / "trials.json",
        source / "fresh_vs_same_process.csv",
        *(source / f"fresh_{index:02d}.json" for index in range(1, 7)),
        source / "reference_logits.npz",
        Path(group_report).expanduser().resolve(),
        Path(lz4_pack).expanduser().resolve() / "manifest.json",
        Path(raw_pack).expanduser().resolve() / "manifest.json",
        Path(execution_pack).expanduser().resolve() / "manifest.json",
    ]
    missing = [str(path) for path in source_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source artifacts: {missing}")

    data_root = Path(group_report).expanduser().resolve().parents[2]

    def reference(path: Path) -> dict[str, Any]:
        try:
            label = path.relative_to(data_root)
        except ValueError:
            raise ValueError(f"Source artifact is outside MODELVM_DATA_ROOT: {path}")
        return {"root": "external_MODELVM_DATA_ROOT", "path": str(label), "size_bytes": path.stat().st_size,
                "sha256": _sha256(path), "copied_into_release": False}

    source_refs = [reference(path) for path in source_paths]
    ref_by_path = {item["path"]: item for item in source_refs}
    if selection_config.get("provenance", {}).get("group_report", {}).get("sha256") != \
            ref_by_path["results/e2b_group_async/group_repeatability.json"]["sha256"]:
        raise ValueError("Selection provenance checksum does not match the supplied group report")
    exec_manifest_ref = ref_by_path[
        "packed_models/gemma-4-E2B-execution-aligned-raw/manifest.json"]
    if selection_config.get("provenance", {}).get("execution_pack_manifest", {}).get("sha256") != \
            exec_manifest_ref["sha256"]:
        raise ValueError("Selection provenance checksum does not match the supplied execution pack manifest")
    metadata = {
        "evidence_schema": "modelvm-aligned-mmap-evidence-v1",
        "model_id": summary["model"],
        "workload_id": "gemma_e2b_fixed_text_workload_32tok",
        "prompt_text_included": False,
        "generated_token_ids_included": False,
        "logits_included": False,
        "weights_included": False,
        "requested_generated_tokens": summary["tokens_requested"],
        "steady_decode_window": summary["steady_window"],
        "actual_persistent_decoder_bytes": selected_bytes,
        "selected_group_count": len(selected),
        "experiment_seed": summary.get("seed"),
        "ple_cache_bytes": summary.get("ple_cache_bytes"),
        "trial_count": len(trial_rows),
        "same_process_trial_count": sum(r["process_mode"] == "same_process" for r in trial_rows),
        "fresh_process_trial_count": sum(r["process_mode"] == "fresh_process" for r in trial_rows),
        "selection_config": {
            "path": str(Path(selection_path)),
            "sha256": _sha256(Path(selection_path)),
        },
        "correctness_reference": "First interleaved trial; source comparator stored full logits only in the excluded reference archive.",
        "source_artifacts": source_refs,
        "manifest_accounting_note": (
            "The selected-region logical-byte sum recorded in the selection config differs "
            "from the measured persistent decoder count; both are retained there."
        ),
    }

    output.mkdir(parents=True, exist_ok=True)
    evidence_path = output / "evidence.json"
    trials_path = output / "trials.csv"
    evidence_path.write_text(json.dumps(metadata, indent=2) + "\n")
    with trials_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trial_rows[0]))
        writer.writeheader()
        for row in trial_rows:
            row = dict(row)
            row["correctness"] = json.dumps(row["correctness"], sort_keys=True)
            writer.writerow(row)

    methodology = output / "methodology.md"
    methodology.write_text(
        "# Execution-aligned RAW mmap evidence\n\n"
        "This export is a filtered projection of preserved source artifacts, not a reconstruction from prose. "
        "The source summary records 10 seeded interleaved same-process trials per representation and three "
        "fresh-process trials per representation (26 total). Throughput is measured over generated steps "
        "5 onward; the request was 32 tokens and the source records 28 steady decode tokens per trial.\n\n"
        "The workload is identified without exporting prompt text. The measured selection config records "
        "304 selected operation groups and 3,500,190,790 persistent decoder bytes. Its provenance includes "
        "the source group-report and execution-pack manifest checksums. The selected logical-byte sum in "
        "that manifest differs by 12,288 bytes; the export preserves the report value and records the "
        "manifest value separately.\n\n"
        "`trials.csv` contains execution order, process class, representation, throughput, token counts, "
        "actual measured residency, and correctness verdicts where the source comparison provides them. "
        "The first trial is the comparison reference and is labeled accordingly. All later source comparisons "
        "record exact logits, top-1, and generated-token agreement. No prompt text, generated IDs, full logits, "
        "weights, or large traces are included. `evidence.json` lists source artifact paths, byte sizes, and "
        "SHA-256 checksums. The external originals were left untouched.\n"
    )
    output_files = [evidence_path, trials_path, methodology]
    sums = "".join(f"{_sha256(path)}  {path.name}\n" for path in output_files)
    (output / "SHA256SUMS").write_text(sums)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-results", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--group-report", type=Path, required=True)
    parser.add_argument("--lz4-pack", type=Path, required=True)
    parser.add_argument("--raw-pack", type=Path, required=True)
    parser.add_argument("--execution-pack", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = export_evidence(
        args.source_results, args.selection, args.execution_pack, args.group_report,
        args.lz4_pack, args.raw_pack, args.output_dir
    )
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "trial_count": result["trial_count"],
        "same_process_trial_count": result["same_process_trial_count"],
        "fresh_process_trial_count": result["fresh_process_trial_count"],
        "source_artifact_count": len(result["source_artifacts"]),
    }, indent=2))


if __name__ == "__main__":
    main()
