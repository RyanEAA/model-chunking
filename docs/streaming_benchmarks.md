# Initial streaming and codec measurements

These measurements exercise the synthetic benchmark on the M4 Mac mini using
Python 3.13, PyTorch 2.14, LZ4 4.4.5, and Zstandard 0.25.0. They are early
pipeline measurements, not model generation speed. Each simulated token traverses
12 chunks of 1 MiB each; each chunk incurs a 3 ms compute delay. The compressed
files fit in the OS page cache, so the test measures repeated file reads and
decode work, not physical cold SSD throughput. The 2.5 GB/s storage figure is
an explicit assumption used only for codec ranking and lower-bound estimates.

## IMPLEMENTED

- The zlib pack remains the bit-exact Milestone 1 reference codec.
- The codec benchmark checks reversible transforms plus zlib, LZ4, and
  Zstandard levels 1 and 3. It ranks by `compressed_size / storage_bandwidth +
  original_size / decode_bandwidth`, then reports effective delivery bandwidth.
- The synthetic repeated-pass benchmark runs serial read/decode/compute,
  one-window-ahead read/decode prefetch, and independent storage, decompression,
  and compute stages.
- The window planner fills a configured active working-set budget with
  sequential chunks. The benchmark accepts a window chunk limit and separate
  decompressed warm-cache budget.
- FIFO, LRU, Belady next-use, and reload-cost-aware cache simulations report hit
  rates, cold reads, decompressions, promotions, and evictions.
- Runtime rows record tokens/sec, first-token and steady-state latency, file
  read/decode/compute time, parameter wait proxy, cache rates, bytes moved per
  generated token, lower bounds, and active/process memory high-water estimates.

## VERIFIED

`16 passed` in the Milestone 1 and streaming test suite. A missing reversible
decoder for `xor_prev` was fixed. NumPy is listed as a development dependency
because the exact-byte format tests and current PyTorch byte-view path use it.

No model was downloaded and no Gemma integration was attempted.

## MEASURED

The reported synthetic throughput includes each mode's full five passes. Values
are single-run observations, so small differences should be confirmed with
repeats. MB uses decimal units in tables; active windows are shown in MiB.

In the no-warm-cache three-stage run, the theoretical storage-only lower limit
is 1.98 ms/token and the measured-decompression lower limit is 20.80 ms/token;
the overlapped stage lower limit is therefore 20.80 ms/token. Measured time to
first simulated token is 52.8 ms and steady latency is 44.7 ms/token. With the
12 MiB warm cache, the corresponding lower limits are 0.40 ms/token from storage
and 7.64 ms/token from decompression (7.64 ms overlapped), versus 58.1 ms first
token and 44.3 ms steady-state latency. These are based on a 2.5 GB/s assumed
storage rate and measured in-process zlib decoding; the synthetic compute delay
and scheduling also contribute to measured latency.

| Mode | Warm cache | Active window | Tokens/sec | Steady ms/token | Parameter wait (sum) | Cold MB/token | Decoded MB/token | Moved MB/token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Serial | 0 MiB | 4 MiB | 14.49 | 69.86 | 121 ms | 4.95 | 12.58 | 30.12 |
| Prefetch | 0 MiB | 4 MiB | 21.34 | 45.0 | 10 ms | 4.95 | 12.58 | 30.12 |
| Three-stage pipeline | 0 MiB | 4 MiB | 21.53 | 44.7 | 8 ms | 4.95 | 12.58 | 30.12 |
| Serial | 12 MiB | 4 MiB | 20.44 | 44.9 | 20 ms | 0.99 | 2.52 | 16.09 |
| Prefetch | 12 MiB | 4 MiB | 21.02 | 44.8 | 14 ms | 0.99 | 2.52 | 16.09 |
| Three-stage pipeline | 12 MiB | 4 MiB | 21.23 | 44.3 | 13 ms | 0.99 | 2.52 | 16.09 |
| Three-stage pipeline | 12 MiB | 1 MiB | 20.94 | 45.5 | 12 ms | 0.99 | 2.52 | 16.09 |

With no warm cache, prefetch improved aggregate throughput 1.47x over serial;
the three-stage pipeline reached 1.49x. Its steady latency fell from 69.9 ms to
44.7 ms per traversal. The consumer's parameter wait proxy fell from 121 ms
serially to 8 ms in the pipeline. In the warm-cache runs, 48 of 60 chunk requests
hit (80% overall); all accesses in passes 2 through 5 hit, avoiding 48 reads and
48 decompressions. Cold storage bytes fell 80%, from 4.95 MB to 0.99 MB per
simulated token.

For the separate 4 MiB replacement-policy simulation, FIFO and LRU each had 0
hits over 60 accesses. Belady and the reload-cost-aware next-use score each had
15 hits (25%). Chunk sizes and estimated reload costs were nearly uniform in
this trace, so the cost-aware score matched Belady; varied chunk sizes and codec
costs are needed to test whether reload-cost weighting changes decisions.

Changing the active window from 1 MiB to 4 MiB in the warm-cache pipeline raised
the active parameter working set fourfold, while throughput differed by less
than 2% in this single run, favoring the 1 MiB window. This workload does not
show a windowing speedup; repeat measurements with larger chunks and more
realistic compute are needed. A full warm cache fits this 12 MiB model and
eliminates cold misses after the first traversal, supporting the locality
hypothesis for this trace.

The active working set is the execution window (4 MiB or 1 MiB in the table),
while the 12 MiB warm cache retains decompressed chunks separately. The reported
process memory is a process high-water estimate and includes Python, buffers,
the warm cache, and benchmark setup; it is not the active parameter residency.
Accelerator utilization is unavailable for this CPU-only synthetic workload.
The parameter-wait number measures time the compute consumer waits for ready
windows; it is not a measured MPS stall counter.

## Compression results

The benchmark processed an 8 MiB reproducible float-like byte stream, using an
assumed storage bandwidth of 2.5 GB/s. Best effective delivery bandwidths were:

| Transform + codec | Ratio | Decode MB/s | Delivery ms | Effective GB/s |
|---|---:|---:|---:|---:|
| Raw + LZ4 | 1.86x | 2601 | 5.02 | 1.670 |
| Byte shuffle + Zstandard 3 | 3.78x | 1515 | 6.43 | 1.305 |
| Byte shuffle + Zstandard 1 | 3.79x | 1496 | 6.49 | 1.292 |
| Byte shuffle + LZ4 | 3.60x | 1403 | 6.91 | 1.214 |
| Raw + Zstandard 3 | 2.76x | 1293 | 7.70 | 1.089 |
| Raw + Zstandard 1 | 2.58x | 1125 | 8.75 | 0.958 |
| Byte shuffle + zlib reference | 3.82x | 863 | 10.59 | 0.792 |
| Raw + zlib reference | 2.58x | 862 | 11.03 | 0.761 |

Raw+LZ4 wins this sample despite a lower compression ratio than byte-shuffled
Zstandard. This result depends on the synthetic distribution, measured decode
rates, and assumed storage speed. It does not select the production codec.
`xor_prev` is exactly reversible but its current Python implementation is slow;
it is retained as a transform experiment and should not be used for inference.

## Apple Silicon CPU-to-MPS placement

This host reports PyTorch 2.14 MPS built and available. I copied CPU float32
tensors to MPS and synchronized after each operation. Median of eight iterations:

| Tensor size | `cpu_tensor.to("mps")` | Preallocated MPS `copy_` | Effective bandwidth |
|---:|---:|---:|---:|
| 1 MiB | 0.574 ms | 0.573 ms | 1.7 GiB/s |
| 8 MiB | 1.089 ms | 1.116 ms | 7.1 GiB/s |
| 32 MiB | 1.571 ms | 1.543 ms | 20.1 GiB/s |

Reusing the destination buffer did not materially reduce transfer time in this
microbenchmark; it can still avoid repeated destination allocations. A 32 MiB
MPS tensor raised `torch.mps.current_allocated_memory()` by 32 MiB, which returned
to zero after dropping the tensor and synchronizing. `driver_allocated_memory()`
stayed near 1.07 GB after startup, consistent with allocator retention. These
are placement microbenchmarks, not a transformer layer copy profile.

Apple documents shared storage for Metal buffers on Apple GPUs, and PyTorch's
`torch.from_file` currently documents CPU tensors only. A CPU mapped file still
requires a path into an MPS tensor in this tested PyTorch API. No custom shared
`MTLBuffer` route or zero-copy bridge was implemented. See Apple's
[Metal shared storage](https://developer.apple.com/documentation/metal/mtlstoragemode/shared)
and PyTorch's [`torch.from_file`](https://docs.pytorch.org/docs/stable/generated/torch.from_file.html)
documentation.

## FAILED / LIMITATIONS

- No cold-cache physical SSD experiment, actual model tokens/sec, MPS utilization,
  or real model device stall measurement has been made. CPU-to-MPS placement was
  measured separately above.
- No 128 MiB through 4 GiB Pareto sweep was run. The synthetic model is only
  12 MiB; its configurable chunk and budget arguments support larger cases, but
  those runs should use representative model data and controlled memory.
- The one-layer and 4-layer window comparison did not show a substantial speed
  advantage under the current synthetic workload.
- Process RSS high-water includes Python and benchmark buffers and is not a
  precise device/parameter allocation measurement.
- Codec timings are a short single run per pair and include reversible decode
  transform time where used. Repeat with several real tensor types before codec
  selection.

## CURRENT BOTTLENECK

The serial path is limited by per-window read/decompression stalls. Prefetch and
the three-stage pipeline hide most of these costs for this CPU-delay workload.
When warm cache hits dominate, simulated compute becomes the main per-pass cost.
At this point the benchmark's synthetic compute does not model transformer
matrix operations, MPS dispatch, tensor placement, or autoregressive KV-cache
behavior.

## NEXT EXPERIMENT

Repeat each mode at least five times with a 32-chunk workload and multiple
window/cache budgets. Include 1-layer and budget-filling windows, warm capacities
below and above model size, and report median plus spread. Add a controlled
physical-read cold-cache setup, then profile representative MPS layer placement
with CPU-decompressed tensors and reusable output buffers. Use those results to
choose a cache/window policy before integrating a small model. Then compare
ModelVM against an AirLLM-style stream using the same checkpoint, prompt, output
length, and memory accounting.

Machine-readable outputs are in [`results/`](../results/): codec rankings,
three streaming modes, warm-cache runs, one-layer windows, and cache-policy
simulations.
