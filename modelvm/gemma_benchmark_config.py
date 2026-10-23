"""CPU-only helpers for Gemma benchmark packs and measured selections.

This module deliberately imports only the Python standard library so pack
validation and selection export never initialize MLX or query MPS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


MODEL_ID = "google/gemma-4-E2B"
SELECTION_SCHEMA = "modelvm-gemma-selection-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_manifest(pack_path: str | Path) -> tuple[Path, dict[str, Any]]:
    root = Path(pack_path).expanduser().resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing ModelVM manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read ModelVM manifest: {manifest_path}") from exc
    if manifest.get("format") != "modelvm" or manifest.get("format_version") != 1:
        raise ValueError(f"Unsupported ModelVM manifest: {manifest_path}")
    return manifest_path, manifest


def resolve_pack_paths(
    lz4_pack: str | Path,
    raw_pack: str | Path,
    execution_pack: str | Path,
) -> dict[str, dict[str, Any]]:
    """Resolve and validate all three explicitly supplied Gemma packs."""
    specs = (
        ("lz4", lz4_pack, "lz4", "chunked"),
        ("raw", raw_pack, "raw", "chunked"),
        ("execution_mmap", execution_pack, "raw", "execution_aligned_raw"),
    )
    identities: dict[str, dict[str, Any]] = {}
    model_ids: set[str] = set()
    for name, path, expected_codec, expected_layout in specs:
        manifest_path, manifest = _read_manifest(path)
        codec = manifest.get("compression")
        layout = manifest.get("layout", "chunked")
        if codec != expected_codec:
            raise ValueError(
                f"{name} pack at {manifest_path} must use {expected_codec}, got {codec!r}"
            )
        if layout != expected_layout:
            raise ValueError(
                f"{name} pack at {manifest_path} must use {expected_layout}, got {layout!r}"
            )
        model_id = manifest.get("model_metadata", {}).get("model_id")
        if model_id:
            model_ids.add(model_id)
        identities[name] = {
            "path": str(manifest_path.parent),
            "layout": layout,
            "compression": codec,
            "chunk_count": len(manifest.get("chunks", ())),
            "logical_bytes": manifest.get("model_metadata", {}).get("logical_tensor_bytes"),
            "manifest_sha256": _sha256(manifest_path),
        }
    if len(model_ids) > 1 or (model_ids and model_ids != {MODEL_ID}):
        raise ValueError(f"Pack model IDs do not consistently identify {MODEL_ID}: {sorted(model_ids)}")
    identities["mmap"] = dict(identities["raw"])
    return identities


def _validate_selection(
    selection: dict[str, Any], execution_pack: str | Path
) -> tuple[list[str], int]:
    if selection.get("schema") != SELECTION_SCHEMA:
        raise ValueError(f"Selection schema must be {SELECTION_SCHEMA!r}")
    if selection.get("model_id") != MODEL_ID:
        raise ValueError(f"Selection model_id must be {MODEL_ID!r}")
    groups = selection.get("selected_groups")
    if not isinstance(groups, list) or not groups or any(
        not isinstance(group, str) or not group for group in groups
    ):
        raise ValueError("selected_groups must be a non-empty list of group names")
    if len(groups) != len(set(groups)):
        raise ValueError("selected_groups contains duplicate names")
    budget = selection.get("actual_persistent_warm_bytes")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("actual_persistent_warm_bytes must be a positive integer")

    manifest_path, manifest = _read_manifest(execution_pack)
    if manifest.get("compression") != "raw" or manifest.get("layout") != "execution_aligned_raw":
        raise ValueError(f"Selection requires an execution-aligned RAW pack: {manifest_path}")
    pack_model = manifest.get("model_metadata", {}).get("model_id")
    if pack_model != MODEL_ID:
        raise ValueError(f"Execution pack must identify {MODEL_ID!r}, got {pack_model!r}")
    regions = manifest.get("execution_layout", {}).get("regions", {})
    unknown = sorted(set(groups) - set(regions))
    if unknown:
        raise ValueError(f"Selection contains groups absent from execution pack: {unknown[:5]}")
    return groups, budget


def load_selection_config(
    selection_path: str | Path, execution_pack: str | Path
) -> tuple[list[str], int]:
    """Read a standalone measured selection and check it against the pack."""
    path = Path(selection_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing selection configuration: {path}")
    try:
        selection = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read selection configuration: {path}") from exc
    if not isinstance(selection, dict):
        raise ValueError("Selection configuration must be a JSON object")
    return _validate_selection(selection, execution_pack)


def export_selection_config(
    group_report_path: str | Path,
    execution_pack: str | Path,
    frontier_point: int,
    output_path: str | Path,
) -> dict[str, Any]:
    """Export the recorded measured group set without copying prompt/results."""
    report_path = Path(group_report_path).expanduser().resolve()
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing measured group report: {report_path}")
    try:
        report = json.loads(report_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read measured group report: {report_path}") from exc
    if not isinstance(frontier_point, int) or isinstance(frontier_point, bool) or frontier_point < 0:
        raise ValueError("frontier_point must be a non-negative integer")
    if report.get("model") != MODEL_ID:
        raise ValueError(f"Measured report must identify {MODEL_ID!r}")
    points = report.get("near_full_frontier")
    if not isinstance(points, list) or frontier_point >= len(points):
        raise ValueError(f"Measured report has no near_full_frontier point {frontier_point}")
    point = points[frontier_point]
    repeats = point.get("repeat_rows")
    if not isinstance(repeats, list) or not repeats:
        raise ValueError("Selected frontier point has no measured repeat_rows")
    selected = repeats[0].get("selected_groups")
    budget = point.get("actual_persistent_warm_bytes")
    repeated_budget = repeats[0].get("actual_persistent_warm_bytes")
    if budget != repeated_budget:
        raise ValueError("Frontier and first repeat report inconsistent persistent byte counts")

    manifest_path, manifest = _read_manifest(execution_pack)
    regions = manifest.get("execution_layout", {}).get("regions", {})
    if manifest.get("compression") != "raw" or manifest.get("layout") != "execution_aligned_raw":
        raise ValueError("Selection export requires an execution-aligned RAW pack")
    if manifest.get("model_metadata", {}).get("model_id") != MODEL_ID:
        raise ValueError(f"Execution pack must identify {MODEL_ID!r}")
    if not isinstance(selected, list) or not selected or any(not isinstance(x, str) for x in selected):
        raise ValueError("First repeat selected_groups must be a non-empty list of names")
    if len(selected) != len(set(selected)):
        raise ValueError("Measured selection contains duplicate group names")
    unknown = sorted(set(selected) - set(regions))
    if unknown:
        raise ValueError(f"Measured selection contains groups absent from execution pack: {unknown[:5]}")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("Measured persistent byte count must be a positive integer")

    manifest_group_bytes = sum(int(regions[group].get("logical_bytes", 0)) for group in selected)
    config = {
        "schema": SELECTION_SCHEMA,
        "model_id": MODEL_ID,
        "selection_method": "measured operation-group selection copied from the source report",
        "frontier_point": frontier_point,
        "source_repeat": repeats[0].get("repeat"),
        "actual_persistent_warm_bytes": budget,
        "selected_groups": selected,
        "manifest_selected_logical_bytes": manifest_group_bytes,
        "manifest_minus_report_bytes": manifest_group_bytes - budget,
        "provenance": {
            "group_report": {
                "artifact": "results/e2b_group_async/group_repeatability.json",
                "sha256": _sha256(report_path),
            },
            "execution_pack_manifest": {
                "artifact": "packed_models/gemma-4-E2B-execution-aligned-raw/manifest.json",
                "sha256": _sha256(manifest_path),
            },
            "selected_groups_source_field": "near_full_frontier[point].repeat_rows[0].selected_groups",
            "persistent_bytes_source_field": "near_full_frontier[point].actual_persistent_warm_bytes",
            "prompt_text_exported": False,
            "trial_measurements_exported": False,
        },
    }
    _validate_selection(config, execution_pack)
    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(config, indent=2) + "\n")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-report", type=Path, required=True)
    parser.add_argument("--execution-pack", type=Path, required=True)
    parser.add_argument("--frontier-point", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = export_selection_config(
        args.group_report, args.execution_pack, args.frontier_point, args.output
    )
    print(json.dumps({
        "output": str(args.output),
        "actual_persistent_warm_bytes": config["actual_persistent_warm_bytes"],
        "selected_group_count": len(config["selected_groups"]),
        "manifest_minus_report_bytes": config["manifest_minus_report_bytes"],
        "group_report_sha256": config["provenance"]["group_report"]["sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
