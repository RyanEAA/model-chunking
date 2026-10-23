# ModelVM

ModelVM is a research prototype for exact-weight local inference with a bounded fast-memory working set. It studies whether a large model can keep selected original parameters resident while retrieving the rest on demand, and measures the resulting correctness, memory use, and throughput tradeoff on consumer hardware.

The real-model path uses Google's original BF16 Gemma 4 E2B checkpoint with MLX on an Apple M4 Mac mini with 16 GB unified memory. ModelVM does not quantize, prune, distill, cast, or otherwise make lossy weight changes. Parameter tiering and layer-wise streaming have prior art; see the [AirLLM comparison](docs/airllm_comparison.md). The project makes no novelty claim for tiering and has no controlled performance comparison against Strata.

## What is implemented

- **Generic lossless packing and selective reads.** `modelvm/format.py` writes a tensor manifest and independently addressable chunks, recording dtype, shape, ranges, and SHA-256 digests. It supports RAW, zlib, LZ4, and Zstandard. `PackedModel` can reconstruct selected tensors or groups.
- **Integrity verification.** Readers support `always`, `once`, and `trusted` modes. `once` verifies immutable local data on first use and was used in the reported steady-state experiments.
- **Storage readers.** `modelvm/storage.py` provides local and HTTP cold-store paths and a bounded verified remote cache. Remote support is infrastructure; its loopback benchmark is not evidence of remote model inference.
- **Gemma-specific packing.** `modelvm/gemma_pack.py` inventories the checkpoint, groups tensors by layer and operation, verifies reconstructed tensor bytes against its local source, and supports canonical chunked packs or an execution-aligned RAW mmap layout.
- **Operation-group residency.** The MLX path can retain selected execution groups across token steps to avoid cyclic reload behavior from naive layer-wise LRU.
- **Selective embedding access.** The large per-layer embedding table is split into vocabulary-row bands and accessed through a bounded cache in the measured E2B path.
- **MLX integration.** `modelvm/gemma_inference.py` uses MLX-LM's Gemma implementation and public weight-loading APIs. Execution-aligned mmap removed the measured split-tensor CPU staging in that path, but MLX still materializes arrays; zero-copy GPU execution has not been established.
- **Supervised benchmarks.** Child processes record durable logs, stage records, process RSS, MLX allocator counters, exit status, timeouts, and system swap samples. These are distinct, overlapping measurements and must not be added together.
- **Coding-agent scaffold.** `modelvm/coding_agent.py` provides bounded workspace tools and a scripted demonstration. Only that scripted demonstration has been validated; real model-generated coding-agent performance has not.

The generic packer is not an architecture-independent inference runtime. The validated architecture-specific inference path is Gemma 4 E2B through MLX-LM. The fact that another model's tensors can be represented by the generic format does not mean that model can run in ModelVM.

## Hardware and storage

Development code is kept in the source checkout on the Mac's internal SSD. Store downloaded checkpoints, generated packs, Hugging Face caches, temporary model data, and large raw results outside the checkout, for example on a separate data volume. Set `MODELVM_DATA_ROOT` to a suitable location on your system; examples below use that variable rather than a machine-specific mount.

The tested path is:

```text
original safetensors -> ModelVM pack -> local file or mmap reader
 -> optional warm MLX operation-group cache -> MLX weight binding -> Gemma execution
```

Mapped payload bytes are logical ranges requested by the process, not measured physical SSD traffic; the operating system page cache may serve reads. Decoder residency is one part of application memory, not total application memory.

## Install and run the supported Gemma workflow

The validated checkpoint is `google/gemma-4-E2B`, original BF16, at immutable Hub revision `d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f`. The official [checkpoint revision page](https://huggingface.co/google/gemma-4-E2B/tree/d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f) is the distribution source. Complete any authentication, repository access, or license-acceptance requirements presented by the distributor before downloading.

### 1. Create an environment and install dependencies

From the repository root, with Python 3.10 or later, create and activate a virtual environment, then install the optional development and Gemma/Apple dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,gemma,apple]'
```

The extras are declared in `pyproject.toml`. This installs code dependencies only; it does not fetch model weights.

### 2. Download the exact validated revision

Choose a separate data location first:

```sh
export MODELVM_DATA_ROOT=/path/to/modelvm-data
```

The `modelvm.gemma_checkpoint` helper does **not** pin its download to the validated revision: it has no `--revision` option and resolves the current Hub head with `HfApi().model_info`. Its `--download` command can therefore fetch a different revision later. For an exact reproduction, call the same Hugging Face `snapshot_download` API with the recorded immutable revision explicitly:

```sh
.venv/bin/python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(os.environ["MODELVM_DATA_ROOT"])
checkpoint = root / "checkpoints" / "gemma-4-E2B"
cache = root / "cache" / "huggingface" / "hub"
snapshot_download(
    repo_id="google/gemma-4-E2B",
    revision="d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f",
    local_dir=str(checkpoint),
    cache_dir=str(cache),
)
PY
```

This downloads the selected repository snapshot and is a substantial network and disk operation. Authenticate with Hugging Face and complete any required model access or license-acceptance step first. Keep the resulting revision information with the downloaded snapshot for reproducibility.

### 3. Build the three comparison packs

These commands match the current `modelvm.gemma_pack` parser. They create an LZ4 chunked pack, a canonical RAW chunked pack, and an execution-aligned RAW pack. Packing and tensor-by-tensor exact verification are substantial disk and I/O work:

```sh
.venv/bin/python -m modelvm.gemma_pack \
  --checkpoint-dir "$MODELVM_DATA_ROOT/checkpoints/gemma-4-E2B" \
  --packed-dir "$MODELVM_DATA_ROOT/packed_models/gemma-4-E2B-lz4" \
  --result-dir "$MODELVM_DATA_ROOT/results/gemma-e2b-pack" \
  --codec lz4 --layout chunked --chunk-mb 2
```

Create the canonical RAW pack used by the mmap comparison:

```sh
.venv/bin/python -m modelvm.gemma_pack \
  --checkpoint-dir "$MODELVM_DATA_ROOT/checkpoints/gemma-4-E2B" \
  --packed-dir "$MODELVM_DATA_ROOT/packed_models/gemma-4-E2B-raw" \
  --result-dir "$MODELVM_DATA_ROOT/results/gemma-e2b-pack-raw" \
  --codec raw --layout chunked --chunk-mb 2
```

The packer compares reconstructed tensors against the local checkpoint bytes for exact dtype, shape, and hash agreement. It does **not** verify the local checkpoint's Hub revision. Its inventory currently records the validated revision as a constant; that metadata is not proof of the source revision. The pinned download command above and retained Hub snapshot metadata provide the revision evidence.

For the headline execution-aligned RAW mmap results, use the execution-aligned layout and RAW codec. It writes each execution group and PLE band in its access order, with aligned fixed views that avoid the measured split-tensor CPU staging copy. This layout is specific to the tested Gemma grouping, not a generic inference layout:

```sh
.venv/bin/python -m modelvm.gemma_pack \
  --checkpoint-dir "$MODELVM_DATA_ROOT/checkpoints/gemma-4-E2B" \
  --packed-dir "$MODELVM_DATA_ROOT/packed_models/gemma-4-E2B-execution-aligned-raw" \
  --result-dir "$MODELVM_DATA_ROOT/results/gemma-e2b-pack-execution-aligned-raw" \
  --codec raw --layout execution_aligned_raw --chunk-mb 2
```

### 4. Run the aligned-versus-canonical comparison

The historical comparison used the measured 304-group selection in [`configs/e2b_execution_aligned_3500.selection.json`](configs/e2b_execution_aligned_3500.selection.json). It records the selected groups and measured persistent byte count, not calibration estimates; provenance hashes identify the external group report and execution-pack manifest used to create it. A 12,288-byte difference remains between that report byte count and the selected regions' logical-byte sum in the current manifest; both values are retained in the config.

The selection file can be regenerated from an existing measured report without rerunning calibration. This CPU-only command reads the report and pack manifest; it does not load a model:

```sh
.venv/bin/python -m modelvm.gemma_benchmark_config \
  --group-report "$MODELVM_DATA_ROOT/results/e2b_group_async/group_repeatability.json" \
  --execution-pack "$MODELVM_DATA_ROOT/packed_models/gemma-4-E2B-execution-aligned-raw" \
  --frontier-point 0 \
  --output configs/e2b_execution_aligned_3500.selection.json
```

The historical RAW mmap trials use `gemma_low_copy_benchmark`, which selects `mmap` and `execution_mmap` and passes the selected groups to the internal runtime with RAW mmap enabled. All three pack paths are explicit:

```sh
.venv/bin/python -m modelvm.gemma_low_copy_benchmark \
  --checkpoint "$MODELVM_DATA_ROOT/checkpoints/gemma-4-E2B" \
  --lz4-pack "$MODELVM_DATA_ROOT/packed_models/gemma-4-E2B-lz4" \
  --raw-pack "$MODELVM_DATA_ROOT/packed_models/gemma-4-E2B-raw" \
  --execution-pack "$MODELVM_DATA_ROOT/packed_models/gemma-4-E2B-execution-aligned-raw" \
  --selection-config configs/e2b_execution_aligned_3500.selection.json \
  --frontier-point 0 --representations mmap execution_mmap \
  --tokens 32 --repeats 10 --fresh-repeats 3 --seed 48271 \
  --output-dir "$MODELVM_DATA_ROOT/results/e2b_execution_aligned_raw/validated_3500"
```

This is a substantial model workload. The `gemma_inference` CLI is a separate LZ4 comparison path and does not expose RAW mmap mode. These reproduction commands were checked against the current parser and CPU-only configuration tests; no pack or inference command was run. Historical trial data recovered from the external SSD is summarized in the [execution-aligned RAW mmap report](docs/e2b_execution_aligned_raw.md), with [sanitized per-trial evidence](results/e2b_execution_aligned_raw/validated_3500/trials.csv), [methodology and source checksums](results/e2b_execution_aligned_raw/validated_3500/methodology.md), and [evidence metadata](results/e2b_execution_aligned_raw/validated_3500/evidence.json).

### 5. Run a small supported inference example

This command runs a real MLX model workload, even though it requests just one generated token. It loads the model and should be treated as a substantial workload:

```sh
.venv/bin/python -m modelvm.gemma_inference \
  --checkpoint "$MODELVM_DATA_ROOT/checkpoints/gemma-4-E2B" \
  --packed "$MODELVM_DATA_ROOT/packed_models/gemma-4-E2B-lz4" \
  --output "$MODELVM_DATA_ROOT/results/gemma-e2b-first-inference.json" \
  --prompt "The capital of France is" --warm-gib 3.5 --new-tokens 1
```

The validated experiments covered text inference only. Audio and vision paths were not evaluated.

For caller-provided tensors, the generic Python API is available:

```python
from modelvm import pack_state_dict, PackedModel

pack_state_dict(model.state_dict(), "model.mvm",
                chunk_size_bytes=64 * 1024 * 1024)
packed = PackedModel("model.mvm", verify_mode="once")
weight = packed.load_tensor("layer.weight")
```

This API starts with a `state_dict` already resident in host memory. It is not the low-memory Gemma inference path and does not provide support for arbitrary model architectures.

## Development and testing

Install the development dependencies with the command above. For an explicitly selected CPU-only subset, run:

```sh
.venv/bin/python -m pytest -q tests/test_gemma_benchmark_config.py tests/test_format.py tests/test_streaming.py
```

This selection imports Torch for CPU tensor tests but does not import MLX or query/initialize Torch MPS; it omits the backend and mmap tests that probe GPU availability. Do not replace it with unrestricted `pytest` when a CPU-only check is intended. Release reproducibility checks additionally cover the standalone selection and evidence configuration without MLX/MPS. Those checks do not verify model packing or inference.

Lightweight synthetic storage/streaming commands from the project are:

```sh
.venv/bin/python -m modelvm.compression.benchmark --size-mb 8 --storage-gbps 2.5 --output-dir results
.venv/bin/python -m modelvm.stream_benchmark --chunks 12 --chunk-mb 1 --passes 5 \
  --hot-budget-mb 4 --window-chunks 4 --warm-budget-mb 12 --compute-ms 3 \
  --output-dir results
```

The following example runs an MPS transformer workload and is substantial:

```sh
.venv/bin/python -m modelvm.transformer_benchmark --scales 512 1024 2048 --device mps \
  --passes 3 --chunk-mb 16 --window-mb 256 --warm-cache-mb 512 \
  --output-dir results/transformer_m4
```

Synthetic benchmark “tokens” are repeated parameter traversals, not language-model tokens. Timing depends on the synthetic compute and filesystem cache.

## Saved findings

These are separate experiment batches; absolute speeds across the tables are not directly comparable.

### Execution-aligned versus canonical RAW mmap

Ten seeded, interleaved 32-token trials at exactly **3,500,190,790 persistent decoder bytes** produced these medians:

| Layout | Median throughput | Trials |
|---|---:|---:|
| Canonical chunked RAW mmap | 8.45 tok/s | 10 |
| Execution-aligned RAW mmap | 13.93 tok/s | 10 |

The aligned layout measured about 1.65× the canonical median. Saved comparisons showed exact logits, top-1 IDs, and generated IDs matched. It also removed the measured split-tensor CPU staging copy. It still materializes MLX arrays. See the [ten-trial execution-aligned RAW mmap report](docs/e2b_execution_aligned_raw.md) and the separate [control refresh](docs/e2b_aligned_control_2026-10-06.md).

### Lower-residency frontier

The separate lower-residency study has 36 completed supervised trials: three prompts, four residency configurations, and three randomized repeats per cell, with 64 requested generated tokens. The table reports per-cell median throughput:

| Persistent decoder bytes | Prose | Code | Repository |
|---:|---:|---:|---:|
| 2,499,861,574 | 6.78 tok/s | 9.35 tok/s | 6.80 tok/s |
| 2,996,886,598 | 7.05 tok/s | 6.01 tok/s | 6.77 tok/s |
| 3,500,190,790 | 8.85 tok/s | 9.37 tok/s | 7.62 tok/s |
| 3,726,695,494, full-warm | 9.38 tok/s | 9.55 tok/s | 9.78 tok/s |

At 2.5 GB, persistent decoder bytes were about 33% below full-warm and measured throughput retained roughly 70–98% of that control across these prompts. Every constrained generated token-ID sequence matched its corresponding full-warm sequence. Full-warm is ModelVM's custom control, not ordinary unmodified MLX-LM. The three repeats per cell and unusually variable, non-monotonic code result limit conclusions. See the [Gemma runtime report](docs/gemma_e2b_runtime.md) and saved artifacts under `$MODELVM_DATA_ROOT/results/e2b_lower_frontier_2026-10-06/matrix_64tok/` when available.

A 12,288-byte discrepancy remains between this batch's full-warm manifest sum and an older reference sum. It has not been localized to a tensor or group. Process RSS, MLX allocator memory, system swap, decoder residency, and logical mapped bytes are different measurements; they do not sum to total application memory or physical SSD traffic.

At the lower budget, profiling found about 63.5 ms per token of MLX materialization in one profile, while compute remained substantial. Timing buckets overlap and must not be summed. The result does not establish zero-copy execution.

## Correctness and baseline limits

- The initial short text run matched saved logits exactly, as well as top-1 predictions and next-token IDs. This is a small correctness sample, not a quality or long-generation evaluation.
- The aligned-versus-canonical batch matched logits, top-1 IDs, and generated IDs.
- The 36-trial lower-residency generated token sequences matched full-warm controls. A later numeric-logit validation **did not finish**, so numeric-logit equivalence is not established for that matrix.
- An ordinary BF16 MLX-LM load-only probe succeeded, but generation was deferred after swap growth to about 4.47 GiB. This is memory-pressure evidence, not proof of OOM, model non-fit, or an ordinary-baseline generation result.
- The saved lower-residency full-warm accounting differs by 12,288 bytes from the older reference; the cause is unknown.

## Reproducibility, attribution, and license status

For same-residency implementation comparisons, hold the prompt, selected operation groups, exact persistent decoder budget, PLE cache, verification mode, token count, and steady decode window constant. Randomize/interleave paired trials and keep fresh-process results separate. A residency-frontier comparison intentionally changes the selected operation groups to reach each target decoder budget; compare each constrained point with its corresponding full-warm control. Report RSS, MLX allocator counters, swap, logical mapped bytes, and staging separately. Do not infer physical SSD traffic from mapped byte counts.

Large model and raw experiment artifacts are excluded from source release; `.gitignore` keeps compact summary JSON/CSV and synthetic test fixtures available for deliberate publication. The principal saved experiment locations are:

- `$MODELVM_DATA_ROOT/results/e2b_execution_aligned_raw/validated_3500/`
- `$MODELVM_DATA_ROOT/results/e2b_lower_frontier_2026-10-06/matrix_64tok/`
- `$MODELVM_DATA_ROOT/results/e2b_lower_frontier_2026-10-06/correctness_8tok/`

Relevant background includes [AirLLM](docs/airllm_comparison.md), documented as prior art with links to its upstream README and implementation. Checkpoint acquisition and model terms belong to the upstream Gemma distribution; they are separate from the terms for ModelVM source code. **No code `LICENSE` file is currently present in this repository, so the ModelVM code license remains unspecified.** Do not infer one from the model's terms.

## Next research steps

After experiments are explicitly resumed:

1. Repair numeric-correctness aggregation and complete numeric-logit comparisons for each workload and residency setting.
2. Inspect the individual trials behind the non-monotonic code result and reconcile the 12,288-byte full-warm accounting difference.
3. Test one bounded optimization for repeated MLX materialization at matched memory budgets, with exactness and supervised memory/throughput measurements.
4. Evaluate a small real-model coding-agent task before increasing its scope; the current scripted demonstration is not model evidence.
5. Compare against prior work only after a literature review and controlled, matched experiments.

See the [Gemma runtime report](docs/gemma_e2b_runtime.md), [tensor layout](docs/gemma_e2b_layout.md), [streaming benchmarks](docs/streaming_benchmarks.md), and [transformer-block benchmarks](docs/transformer_block_benchmarks.md) for details.
