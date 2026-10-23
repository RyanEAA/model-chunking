"""Plan and safely download the original Gemma 4 E2B repository to external storage."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

MODEL_ID = "google/gemma-4-E2B"
DEFAULT_ROOT = Path("/Volumes/SanDISK/modelvm")


def _configure_hf_paths(root: Path) -> dict[str, str]:
    paths = {"HF_HOME": str(root / "cache" / "huggingface"),
             "HF_HUB_CACHE": str(root / "cache" / "huggingface" / "hub"),
             "HF_XET_CACHE": str(root / "cache" / "huggingface" / "xet"),
             "HF_ASSETS_CACHE": str(root / "cache" / "huggingface" / "assets")}
    os.environ.update(paths)
    for path in paths.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    return paths


def _check_volume(root: Path, required_free: int = 30 * 1024**3) -> dict:
    volume = root.parents[0]
    if not volume.is_mount() or not volume.is_dir() or not os.access(volume, os.W_OK):
        raise RuntimeError(f"External storage is not mounted and writable: {volume}")
    usage = shutil.disk_usage(volume)
    if usage.free < required_free:
        raise RuntimeError(f"Insufficient free space on {volume}: need at least "
                           f"{required_free / 1024**3:.1f} GiB, have {usage.free / 1024**3:.1f} GiB")
    for child in ("checkpoints", "packed_models", "cache", "temp", "results"):
        (root / child).mkdir(parents=True, exist_ok=True)
    return {"volume": str(volume), "total_bytes": usage.total,
            "available_bytes": usage.free}


def _repo_info(repo_id: str):
    from huggingface_hub import HfApi
    return HfApi().model_info(repo_id, files_metadata=True)


def build_plan(repo_id: str = MODEL_ID, root: Path = DEFAULT_ROOT) -> dict:
    hf_paths = _configure_hf_paths(root)
    volume = _check_volume(root)
    info = _repo_info(repo_id)
    files = [{"path": item.rfilename, "size_bytes": getattr(item, "size", None)}
             for item in info.siblings]
    exact_source = sum(item["size_bytes"] or 0 for item in files)
    if not exact_source:
        # Public repository tree currently reports 10.3 GB; fail closed if API metadata
        # omits sizes instead of silently treating a huge checkpoint as a small download.
        raise RuntimeError("Hub metadata did not report file sizes; cannot make a safe download plan")
    packed_estimate = int(exact_source * 1.02)
    scratch_reserve = 2 * 1024**3
    result_reserve = 500 * 1024**2
    peak = exact_source + packed_estimate + scratch_reserve + result_reserve
    remaining = volume["available_bytes"] - peak
    if remaining < 50 * 1024**3:
        raise RuntimeError(f"Planned peak leaves less than 50 GiB free: {remaining / 1024**3:.1f} GiB")
    card_data = info.card_data
    license_id = (card_data.get("license") if isinstance(card_data, dict)
                  else getattr(card_data, "license", None))
    return {
        "model_id": repo_id,
        "revision": info.sha,
        "license": license_id,
        "files": files,
        "checkpoint_download_bytes": exact_source,
        "expected_source_checkpoint_bytes": exact_source,
        "estimated_modelvm_lz4_bytes": packed_estimate,
        "temporary_packing_reserve_bytes": scratch_reserve,
        "results_and_logs_reserve_bytes": result_reserve,
        "estimated_peak_external_bytes": peak,
        "external_volume": volume,
        "estimated_remaining_after_peak_bytes": remaining,
        "download_path": str(root / "checkpoints" / "gemma-4-E2B"),
        "packed_path": str(root / "packed_models" / "gemma-4-E2B-lz4"),
        "cache_paths": {key: value for key, value in hf_paths.items()
                        if key != "HF_ASSETS_CACHE"},
        "internal_checkpoint_or_packed_copy": False,
    }


def download(plan: dict, root: Path = DEFAULT_ROOT) -> Path:
    env = plan["cache_paths"]
    os.environ.update(env)
    os.environ["HF_ASSETS_CACHE"] = str(root / "cache" / "huggingface" / "assets")
    destination = Path(plan["download_path"])
    destination.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(repo_id=plan["model_id"], revision=plan["revision"],
                          local_dir=str(destination),
                          cache_dir=env["HF_HUB_CACHE"])
    except Exception as exc:
        name = type(exc).__name__
        if name in {"GatedRepoError", "RepositoryNotFoundError"}:
            raise RuntimeError(
                f"Hugging Face access is required for {plan['model_id']}. Sign in and complete "
                "any required repository access/license step, then rerun the download." ) from exc
        raise RuntimeError(f"Gemma checkpoint download failed: {name}: {exc}") from exc
    actual = sum(path.stat().st_size for path in destination.rglob("*") if path.is_file())
    if actual > plan["checkpoint_download_bytes"] * 1.01:
        raise RuntimeError(f"Downloaded files exceed the plan: {actual} bytes")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=MODEL_ID)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--plan-output", type=Path,
                        default=Path("/Volumes/SanDISK/modelvm/results/gemma_e2b_storage_plan.json"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    plan = build_plan(args.repo_id, args.root)
    args.plan_output.parent.mkdir(parents=True, exist_ok=True)
    args.plan_output.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2))
    if args.download:
        print(f"Downloading {args.repo_id} to {plan['download_path']}", flush=True)
        print(f"Downloaded to {download(plan, args.root)}", flush=True)


if __name__ == "__main__":
    main()
