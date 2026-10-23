# Real transformer-block streaming bridge

This benchmark replaces synthetic delays with an actual pre-norm attention and
gated-MLP transformer block in PyTorch. It uses reproducible FP16 parameters,
32 input positions, causal attention, RMSNorm, Q/K/V, output projection, and
gate/up/down projections. It exercises the existing lossless MVM format and
checks chunk hashes, tensor hashes, and output agreement with the resident
path. No external checkpoint was downloaded.

Run with:

    python -m modelvm.transformer_benchmark --scales 512 1024 2048 --device mps --passes 3 --chunk-mb 16 --window-mb 256 --warm-cache-mb 512 --output-dir results/transformer_m4

Machine-readable results, event traces, SVG timelines, sweeps, and codec
results are in [results/transformer_m4/](../results/transformer_m4/).

## IMPLEMENTED

- Fully resident block reference and identical input activations across modes.
- AirLLM-style serial baseline that loads, materializes, executes, and evicts
  one whole decoder block (one layer) per pass.
- ModelVM serial operator streaming, pipelined operator streaming, and
  pipelined streaming with a persistent decompressed tensor cache.
- Bounded decompressed-chunk cache for reuse between operators within a pass,
  separate from the warm tensor cache retained across passes.
- Exact reconstructed tensor and output checks, per-stage event timestamps,
  residency transitions, and SVG trace generated from the measured events.
- Read, decode, reconstruction, MPS placement, compute and wait timings;
  storage/decompressed/logical bytes per block-pass; cache rates; promotions,
  evictions, decompressions; CPU/MPS parameters; allocator memory; activation
  size estimate; and process RSS high-water.
- Prefetch-distance sweep (0–4), 16–256 MiB execution-window sweep, 0–512 MiB
  warm-cache sweep, repeated traversal, and empirical latency-model prediction.
- MPS CPU tensor placement at 1, 4, 16, 32, 64, 128, and 256 MiB with fresh and
  reused MPS destination buffers.
- Codec and reversible-transform measurements using initialized block weights.

## VERIFIED

The existing Milestone 1 and streaming suite passes: 16 passed. Python byte
compilation passes. Every streamed block output matches the resident output
within rtol=1e-3, atol=1e-3. Results were collected with PyTorch 2.14.0 on
macOS 15.3.1 / Apple M4 MPS. MPS required an out-of-sandbox process in this
session; sandboxed launches inconsistently reported an older macOS deployment
version.

Window admission is enforced against the configured operator staging budget;
the decoded raw-chunk cache uses a separately reserved share. The whole-layer
AirLLM-style row exposes its larger layer working set. Warm-cache memory is
reported separately from the active execution window.

## MEASURED

Each repeated traversal of this single block is a block-pass proxy, not a
generated language-model token. There is no tokenizer, vocabulary projection,
sampling, KV cache, multi-layer model, or autoregressive step loop. First is the
first block pass in a run; resident startup loading is reported separately.

### Execution modes

The table gives local block scales. Throughput is the inverse of steady-state
milliseconds per block pass; first is the first pass latency. Cache hit rates
include the cold first pass. CPU working set is decoded raw-chunk cache plus
staged/reconstructed or warm parameters. MPS active parameters and process RSS
are listed separately. RSS includes Python and runtime memory.

| Hidden | Mode | Steady block passes/sec | First ms | Steady ms | Parameter wait | CPU working set MiB | MPS active MiB | RSS MiB | Cold MB/pass | Decoded MB/pass | Warm hit |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | Resident | 600 | 68.9 | 1.67 | 0% | 8 | 8 | 415 | 0 | 0 | — |
| 512 | AirLLM-style whole-layer serial | 33.9 | 28.8 | 29.54 | 94.7% | 16 | 8 | 421 | 7.35 | 8.00 | 0% |
| 512 | ModelVM pipeline | 36.9 | 30.6 | 27.09 | 87.7% | 14 | 6 | 431 | 7.35 | 8.00 | 0% |
| 512 | Pipeline + warm cache | 194.6 | 31.2 | 5.14 | 81.3% | 16 | 6 | 434 | 2.45 | 2.67 | 66.7% |
| 512 | Serial operator stream, no buffer reuse | 8.9 | 110.9 | 112.12 | 96.2% | 6 | 6 | 438 | 36.76 | 40.01 | 0% |
| 512 | Serial operator stream + buffer reuse | 9.0 | 110.4 | 111.43 | 96.4% | 6 | 6 | 438 | 36.76 | 40.01 | 0% |
| 1024 | Resident | 539 | 8.8 | 1.86 | 0% | 32 | 32 | 564 | 0 | 0 | — |
| 1024 | AirLLM-style whole-layer serial | 9.4 | 106.3 | 106.74 | 97.4% | 64 | 32 | 582 | 29.4 | 32.0 | 0% |
| 1024 | ModelVM pipeline | 9.7 | 108.0 | 102.81 | 94.8% | 40 | 24 | 635 | 29.4 | 32.0 | 0% |
| 1024 | Pipeline + warm cache | 78.2 | 111.6 | 12.78 | 87.1% | 48 | 24 | 635 | 9.8 | 10.7 | 66.7% |
| 2048 | Resident | 237 | 13.4 | 4.21 | 0% | 128 | 128 | 965 | 0 | 0 | — |
| 2048 | AirLLM-style whole-layer serial | 2.4 | 419.1 | 422.91 | 98.4% | 256 | 128 | 965 | 117.6 | 128.0 | 0% |
| 2048 | ModelVM pipeline | 2.5 | 420.8 | 406.75 | 98.0% | 112 | 96 | 965 | 117.6 | 128.0 | 0% |
| 2048 | Pipeline + warm cache | 79.0 | 407.4 | 12.66 | 96.1% | 144 | 96 | 965 | 39.2 | 42.7 | 66.7% |

The CPU working-set column counts the maximum of active operator parameters,
staged pipeline parameters, and retained warm tensors, plus the raw-chunk
cache. At hidden 2048, the non-warm 256 MiB window measured 112 MiB CPU working
set: an 8 MiB raw-chunk cache plus 104 MiB staged/reconstructed parameters.
ModelVM materializes up to 96 MiB of the current operator set on MPS. With a
full warm cache, the CPU footprint rises to 136 MiB.

Resident first pass can include MPS first-use/JIT cost (69 ms at hidden 512)
while its steady pass was about 1.7–2.1 ms across runs. Streaming first pass
includes cold reads and decode. On the 512 block, warm reuse reduced steady
latency from 27.09 to 5.14 ms and cold/decompressed bytes per pass from
7.35/8.00 MB to 2.45/2.67 MB. This is about 5.7x faster steady-state than
whole-layer serial, but about 3.1x slower than warmed resident execution.
Across all three passes, pipeline + warm cache reached 2.3x the whole-layer
serial pass rate.

### Storage/decompression bounds and measured latency

Bounds are calculated from the total measured cold bytes and decoded bytes
divided across all passes. Warm rows therefore include the first cold pass in
the average; steady latency is shown separately.

| Hidden | Mode | Storage lower bound ms/pass | Decompression lower bound ms/pass | Measured mean ms/pass | Measured steady ms/pass |
|---:|---|---:|---:|---:|---:|
| 512 | Pipeline | 0.81 | 16.06 | 28.31 | 27.09 |
| 512 | Pipeline + warm cache | 0.26 | 5.81 | 13.84 | 5.14 |
| 1024 | Pipeline | 5.19 | 64.66 | 104.56 | 102.81 |
| 1024 | Pipeline + warm cache | 1.82 | 21.50 | 45.74 | 12.78 |
| 2048 | Pipeline | 21.12 | 259.44 | 402.31 | 392.98 |
| 2048 | Pipeline + warm cache | 8.18 | 86.41 | 144.29 | 12.66 |

### Measured pipeline overlap and stalls

Trace files include actual timestamps, operation/chunk IDs, thread names, and
residency transitions. At hidden 512, storage reads did not overlap compute;
decompression overlapped for about 1.02 ms of union time and reconstruction for
about 3.18 ms. At hidden 1024, read, decompression, and reconstruction overlapped
for about 1.02, 2.57, and 1.03 ms. At hidden 2048, read and decompression
overlapped for 3.25 and 9.26 ms; reconstruction did not overlap compute.
Overlap is real but small compared with the 86–98% parameter-wait fractions.

Per-operation delivery slack is in delivery_slack_h*.json. It is compute time
minus read, decode, reconstruction, and placement time; values are commonly
negative. The empirical latency model includes predicted/observed time and
error in block_h*.json. Its errors range from below 1% to above 50%, so this is
an initial diagnostic model rather than a validated predictor.

### Prefetch distance

| Operations ahead | Steady block passes/sec | Steady ms/pass | Parameter wait |
|---:|---:|---:|---:|
| 0 | 28.93 | 34.57 | 87.3% |
| 1 | 34.76 | 28.77 | 84.0% |
| 2 | 39.53 | 25.30 | 88.4% |
| 3 | 39.87 | 25.08 | 87.3% |
| 4 | 38.29 | 26.11 | 83.4% |

Distance 3 had the best steady result in this run, but differences are noisy
and not monotonic. Wait fraction remained above 83%; more lookahead did not
hide most parameter delivery.

### Execution-window sweep

With the same 16 MiB packing chunk as the base run, hidden 512 measured
102–103 ms/pass at 16 and 32 MiB because the hot cache could not fit the
backing chunk; at 64 MiB and above it fit and steady time fell to 25–26
ms/pass. At hidden 1024, 32 MiB could hold the operator but not a 16 MiB raw
chunk in its 8 MiB hot-cache share, and measured 265 ms/pass. At 64–256 MiB,
the chunk fit and measured 98–100 ms/pass; 16 MiB could not hold the MLP
operator. At hidden 2048, 128 and 256 MiB measured about 400 ms/pass; smaller
budgets could not hold the 96 MiB MLP operator. The measured Pareto frontier
is recorded in window_pareto_frontier.json. It retains 32 and 128 MiB for
hidden 512, 32 and 256 MiB for hidden 1024, and both 128 and 256 MiB for
hidden 2048.

### Warm-cache sweep at hidden 2048

| Warm budget | Overall hit rate | Cold MB/pass | Steady ms/pass |
|---:|---:|---:|---:|
| 0 MiB | 0% | 117.6 | 395.6 |
| 64 MiB | 5.6% | 117.6 | 414.0 |
| 128 MiB | 38.9% | 73.5 | 105.0 |
| 256 MiB | 50% | 58.8 | 14.9 |
| 512 MiB | 50% | 58.8 | 19.6 |

The hit rate includes the cold first pass. A 50% overall hit rate here means
all accesses on the second of two passes hit warm memory. Increasing the cache
from 256 to 512 MiB has little effect. This shows warm reuse can remove most
storage and decode from later passes on this small block; CPU-to-MPS placement
and Python scheduling remain.

### Codec results on initialized weights

Payload is the 8.39 MB hidden-512 FP16 block. The measured no-cache local read
rate used for codec ranking was about 6.0 GB/s. Score:
compressed size / storage bandwidth + original size / decode bandwidth.

| Transform + codec | Ratio | Compress MB/s | Decode MB/s | Delivery ms | Effective GB/s |
|---|---:|---:|---:|---:|---:|
| Raw + LZ4 | 1.00x | 5453 | 7532 | 2.41 | 3.49 |
| Raw + Zstandard 3 | 1.10x | 1163 | 1404 | 7.15 | 1.17 |
| Raw + Zstandard 1 | 1.10x | 1409 | 1405 | 7.15 | 1.17 |
| Byte shuffle + LZ4 | 1.00x | 1786 | 1798 | 5.96 | 1.41 |
| Byte shuffle + Zstandard 1 | 1.19x | 1134 | 1326 | 7.42 | 1.13 |
| Raw + zlib reference | 1.09x | 44 | 517 | 17.42 | 0.48 |

The full file also includes xor_prev and bit-shuffle pairs. Current Python
transform implementations are extremely slow on random FP16 weights. Raw+LZ4
ranks first for this payload and read rate, but its ratio is near 1 and this
does not select a production codec. Zlib remains the bit-exact reference.

### CPU-to-MPS placement and buffer reuse

Across two 15-repeat fits, fresh tensor placement estimated 0.15–0.18 ms fixed
overhead and 24.7–25.6 GB/s; reused MPS copy estimated 0.12–0.25 ms and
25.1–26.8 GB/s. From 16–256 MiB, effective rates mostly reached 16–28 GB/s;
1–4 MiB timings were dominated by overhead and noise. In the paired serial
operator run, reuse changed throughput from 8.46 to 8.79 passes/sec and
steady time from 117.07 to 113.58 ms. Reconstruction time fell from 20.58 to
13.76 ms, but placement time rose from 11.76 to 13.03 ms; total speedup was
small.

PyTorch MPS allocator current/driver bytes and process RSS are measured
separately. PyTorch exposes allocator allocations, but this benchmark could
not obtain an accelerator compute-utilization counter. Activation payload is
estimated from Q/K/V, attention scores, and gated MLP tensor shapes; it excludes backend workspaces. KV-cache bytes are
zero because this is full-context block computation, not autoregressive cached
attention. No zero-copy CPU/MPS route was assumed or implemented.

## FAILED / LIMITATIONS

- This is one block at a fixed 32-position context, not generation. Pass/sec is
  a block-pass proxy; no real tokens/sec or time-to-first-token claim is made.
- The pipeline overlaps some delivery with MPS compute, but parameter wait
  stays high. Warm streaming remains slower than warmed resident execution.
- Whole-layer AirLLM residency is higher than ModelVM's operator window; CPU,
  MPS, and RSS are reported separately because the residency budgets differ.
- MPS driver allocation includes allocator-retained memory and is not live
  parameter bytes.
- F_NOCACHE was requested on macOS, but small local file reads are not a broad
  SSD characterization.
- Reconstruction is Python byte copying plus integrity hashing, not an
  optimized zero-copy or tensor-native path.

## CURRENT BOTTLENECK

Cold delivery is dominated by zlib decode at roughly 0.47 GB/s, against
multi-GB/s file reads and several-GB/s tensor reconstruction. For warm passes,
CPU-to-MPS placement and Python operator scheduling remain on the path. Short
compute intervals leave parameter wait at 81–98%. Window growth above the
minimum useful chunk/cache size provides little benefit.

## PROJECTED GEMMA BEHAVIOR

Google's current Gemma 4 core overview lists E2B as its smallest core model,
with 5.1B total parameters including embeddings and an approximate 11.4 GB
BF16 inference-memory requirement ([official overview](https://ai.google.dev/gemma/docs/core)).
The estimated BF16 checkpoint download is about 10.2 GB of weight data, plus
small metadata/tokenizer files; its unpacked weight payload is also about
10.2 GB. Applying
the measured initialized-weight zlib ratio gives a rough packed size near
9.3 GB. Keeping source weights and packed output simultaneously would need
roughly 19.5 GB (18.2 GiB) before temporary buffers. This machine currently
has about 9.6 GiB free,
so the experiment is not disk-safe. A full warm cache near 10.2 GB would also
compete with the 16 GiB unified-memory limit.

At the measured zlib decode rate (0.47 GB/s), one cold 10.2 GB traversal would
take roughly 22 seconds to decompress. The measured placement fit implies
about 0.4 seconds for a bulk 10.2 GB transfer; measured local file reads imply
roughly 1–3 seconds to read a 9.3 GB packed payload. This points to
decompression as the likely cold-path bottleneck. These are arithmetic
projections, not Gemma measurements; Gemma's architecture, checkpoint layout,
weight distribution, and kernels can change them.

## GO / NO-GO FOR SMALL GEMMA

**NO-GO with current free internal storage.** Output parity, existing tests,
budget enforcement, actual pipeline overlap, and parameter-wait instrumentation
pass. The storage gate fails: about 19.5 GB of source plus packed files is
projected against 9.6 GiB free, a shortfall of about 8.6 GiB before temporary
buffers. No model download was started.

## NEXT EXPERIMENT

Repeat the block test with operation-aligned smaller chunks and a fast lossless
codec candidate, then sweep MPS prefetch/window settings. Revisit Gemma after
safe disk capacity is available or another volume is mounted; first verify
actual checkpoint size and packing temporary space.
