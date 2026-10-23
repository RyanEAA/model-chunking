import json
import subprocess
import sys
from pathlib import Path

import pytest

from modelvm.gemma_benchmark_config import (
    MODEL_ID,
    SELECTION_SCHEMA,
    export_selection_config,
    load_selection_config,
    resolve_pack_paths,
)
from modelvm.gemma_evidence_export import export_evidence


def _write_pack(root: Path, codec: str, layout: str, regions=None) -> Path:
    root.mkdir(parents=True)
    manifest = {
        "format": "modelvm",
        "format_version": 1,
        "compression": codec,
        "layout": layout,
        "model_metadata": {"model_id": MODEL_ID, "logical_tensor_bytes": 1234},
        "chunks": [{"id": "chunk-0"}],
    }
    if layout == "execution_aligned_raw":
        manifest["execution_layout"] = {
            "regions": regions or {"layer_00_attention": {"logical_bytes": 100}}
        }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def _selection(groups=("layer_00_attention",), budget=100):
    return {
        "schema": SELECTION_SCHEMA,
        "model_id": MODEL_ID,
        "actual_persistent_warm_bytes": budget,
        "selected_groups": list(groups),
    }


def test_explicit_pack_paths_resolve_and_validate_all_required_layouts(tmp_path):
    lz4 = _write_pack(tmp_path / "lz4 pack", "lz4", "chunked")
    raw = _write_pack(tmp_path / "raw pack", "raw", "chunked")
    aligned = _write_pack(tmp_path / "aligned pack", "raw", "execution_aligned_raw")

    packs = resolve_pack_paths(lz4, raw, aligned)

    assert Path(packs["lz4"]["path"]) == lz4.resolve()
    assert Path(packs["raw"]["path"]) == raw.resolve()
    assert Path(packs["mmap"]["path"]) == raw.resolve()
    assert Path(packs["execution_mmap"]["path"]) == aligned.resolve()
    assert all(packs[name]["manifest_sha256"] for name in ("lz4", "raw", "execution_mmap"))


def test_pack_resolution_requires_each_manifest_and_expected_codec(tmp_path):
    lz4 = _write_pack(tmp_path / "lz4", "lz4", "chunked")
    raw = _write_pack(tmp_path / "raw", "raw", "chunked")
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="Missing ModelVM manifest"):
        resolve_pack_paths(lz4, raw, missing)

    bad_raw = _write_pack(tmp_path / "bad-raw", "zlib", "chunked")
    aligned = _write_pack(tmp_path / "aligned", "raw", "execution_aligned_raw")
    with pytest.raises(ValueError, match="raw pack.*must use raw"):
        resolve_pack_paths(lz4, bad_raw, aligned)


def test_selection_export_copies_measured_fields_and_pack_provenance(tmp_path):
    aligned = _write_pack(
        tmp_path / "aligned",
        "raw",
        "execution_aligned_raw",
        {"layer_00_attention": {"logical_bytes": 112}, "layer_01_mlp": {"logical_bytes": 50}},
    )
    report = tmp_path / "group_report.json"
    report.write_text(json.dumps({
        "model": MODEL_ID,
        "prompt": "must not be exported",
        "near_full_frontier": [{
            "actual_persistent_warm_bytes": 100,
            "repeat_rows": [{
                "repeat": 1,
                "actual_persistent_warm_bytes": 100,
                "selected_groups": ["layer_00_attention"],
            }],
        }],
    }))
    output = tmp_path / "selection.json"

    config = export_selection_config(report, aligned, 0, output)

    saved = json.loads(output.read_text())
    assert saved["selected_groups"] == ["layer_00_attention"]
    assert saved["actual_persistent_warm_bytes"] == 100
    assert saved["manifest_selected_logical_bytes"] == 112
    assert saved["manifest_minus_report_bytes"] == 12
    assert saved["provenance"]["group_report"]["sha256"]
    assert "prompt" not in saved
    assert config == saved
    assert load_selection_config(output, aligned) == (["layer_00_attention"], 100)


@pytest.mark.parametrize("bad", [
    {},
    {"schema": SELECTION_SCHEMA, "model_id": MODEL_ID, "actual_persistent_warm_bytes": 100},
    _selection(groups=("layer_00_attention", "layer_00_attention")),
    _selection(groups=("unknown_group",)),
    _selection(budget=0),
])
def test_selection_config_rejects_missing_or_invalid_required_fields(tmp_path, bad):
    aligned = _write_pack(tmp_path / "aligned", "raw", "execution_aligned_raw")
    config_path = tmp_path / "selection.json"
    config_path.write_text(json.dumps(bad))

    with pytest.raises(ValueError):
        load_selection_config(config_path, aligned)


def test_selection_validation_imports_no_mlx_or_touches_mps():
    code = (
        "import sys; import modelvm.gemma_benchmark_config; import modelvm.gemma_evidence_export; "
        "assert not any(name == 'mlx' or name.startswith('mlx.') for name in sys.modules); "
        "assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_evidence_export_omits_prompt_and_generated_ids(tmp_path):
    data_root = tmp_path / "data"
    results = data_root / "results/e2b_execution_aligned_raw/validated_3500"
    results.mkdir(parents=True)
    group_report = data_root / "results/e2b_group_async/group_repeatability.json"
    group_report.parent.mkdir(parents=True)
    group_report.write_text(json.dumps({
        "model": MODEL_ID,
        "prompt": "private prompt text",
        "near_full_frontier": [{
            "actual_persistent_warm_bytes": 100,
            "repeat_rows": [{"repeat": 1, "actual_persistent_warm_bytes": 100,
                             "selected_groups": ["layer_00_attention"]}],
        }],
    }))
    lz4 = _write_pack(data_root / "packed_models/gemma-4-E2B-lz4", "lz4", "chunked")
    raw = _write_pack(data_root / "packed_models/gemma-4-E2B-raw", "raw", "chunked")
    aligned = _write_pack(data_root / "packed_models/gemma-4-E2B-execution-aligned-raw",
                          "raw", "execution_aligned_raw")
    selection = tmp_path / "selection.json"
    export_selection_config(group_report, aligned, 0, selection)
    summary = {
        "model": MODEL_ID,
        "prompt": "private prompt text",
        "tokens_requested": 2,
        "steady_window": "steps >= 1",
        "persistent_decoder_warm_bytes": 100,
        "ple_cache_bytes": 16,
        "seed": 7,
        "all_trials": [
            {"mode": "mmap", "process_mode": "same_process", "trial": 1,
             "replicate": 1, "steady_tokens": 1, "steady_tok_per_sec": 2.0,
             "steady_median_ms_per_token": 500.0, "steady_p95_ms_per_token": 500.0,
             "generated_ids": [11, 12], "correctness_vs_reference": None},
            {"mode": "execution_mmap", "process_mode": "same_process", "trial": 2,
             "replicate": 1, "steady_tokens": 1, "steady_tok_per_sec": 3.0,
             "steady_median_ms_per_token": 333.0, "steady_p95_ms_per_token": 333.0,
             "generated_ids": [11, 12], "correctness_vs_reference": {
                 "max_abs_logit_error": 0.0, "mean_abs_logit_error": 0.0,
                 "top1_agreement": 1.0, "token_ids_equal": True}},
        ],
    }
    (results / "interleaved_summary.json").write_text(json.dumps(summary))
    for name in ("interleaved_representation_trials.csv", "trials.json",
                 "fresh_vs_same_process.csv", "reference_logits.npz",
                 *(f"fresh_{i:02d}.json" for i in range(1, 7))):
        (results / name).write_bytes(b"source artifact fixture")

    output = tmp_path / "export"
    metadata = export_evidence(results, selection, aligned, group_report, lz4, raw, output)

    csv_text = (output / "trials.csv").read_text()
    evidence_text = (output / "evidence.json").read_text()
    assert "private prompt text" not in csv_text + evidence_text
    assert "generated_ids" not in csv_text + evidence_text
    assert "11, 12" not in csv_text + evidence_text
    assert metadata["trial_count"] == 2
    assert metadata["source_artifacts"]
    assert "reference_logits.npz" in evidence_text
    assert (output / "SHA256SUMS").is_file()
