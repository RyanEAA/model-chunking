# Execution-aligned ModelVM control refresh — 2026-10-06

This is a new, short same-batch control, not a replacement for the validated
ten-trial aligned-layout comparison.

## Runtime readiness and scope

The post-reboot tiny MLX evaluation previously completed successfully, so it
was not repeated. No Gemma/MLX/RDKit/SMILES process was present before the two
sequential ModelVM controls. Existing swap was observed (1.79 GiB of 3 GiB),
but was not treated as a failure by itself. No system cache purge or setting
change was used.

Both runs used the existing execution-aligned RAW pack, `verify=once`, 16 MiB
PLE cache, prepared descriptors, the fixed text prompt used by the benchmark,
32 generated tokens, and steps 5 onward. The benchmark has no external
per-process sampler, so its RSS is a process high-water and MLX counters are
reported separately; they must not be added.

## New controls

| Configuration | Decoder persistent bytes | Measured throughput | Median / p95 latency | MLX peak |
|---|---:|---:|---:|---:|
| execution-aligned, constrained | 3,500,190,790 | 12.155 tok/s | 79.73 / 91.44 ms | 4.433 GB |
| execution-aligned, all decoder groups warm | 3,726,683,206 | 13.842 tok/s | 71.78 / 75.36 ms | 4.585 GB |

The constrained point retained 87.8% of this same-batch full-warm throughput
while saving 226,492,416 decoder bytes (6.07%). It mapped 226,492,416 logical
parameter bytes/token and measured zero CPU staging-copy bytes/token. These
are logical mapped payloads, not physical SSD traffic.

## Current bottleneck evidence

For the constrained steady window, timing buckets were: 58.69 ms/token layer
compute, 6.45 ms MLX array creation/evaluation, 2.40 ms public parameter
update, and 0.020 ms reconstruction. These buckets overlap with whole forward
wall time and must not be summed. The full-warm compute figure was 56.07
ms/token. Thus the largest remaining cost is MLX layer compute, not the
already-removed split-tensor assembly. Existing prefetch experiments were
already modest/inconsistent, and no evidence here supports introducing another
scheduler or unsafe binding API.

## Decision

No new runtime optimization, lower-residency frontier, or claimed gain was
accepted in this continuation: doing so would require a calibrated profile
suite and fair 64-token/interleaved trials, which were not collected. The
requested Strata source was not found locally under the repository, ModelVM
data root, or user home search scope, so no source inspection was performed.

Raw controls: `results/e2b_aligned_optimization_2026-10-06/control_3500.json`
and `control_full_warm.json`.
