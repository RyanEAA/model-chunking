# Gemma 4 E2B ModelVM first execution

## Scope and safety

The first real-model run used the original BF16 `google/gemma-4-E2B` checkpoint
at pinned repository revision `d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f`.
The 10,246,621,918-byte checkpoint and 9,980,205,207-byte ModelVM pack live on
`$MODELVM_DATA_ROOT`. No quantized weights or dtype conversion were used.
The model is text-only for this experiment; audio and vision inputs were not run.

The official MLX-LM Gemma 4 implementation was used as the execution
architecture. The reference path streamed original safetensors one layer at a
time. ModelVM streamed operation-aligned LZ4 chunks. A complete resident model
was not loaded because it would also materialize the 4.70 GB per-layer
embedding table and the multimodal components. This is therefore a streamed
source-reference comparison, not a fully resident speed comparison.

## Storage and packing

The external SSD benchmark used a 6 GiB unique scratch payload with cache-bypass
I/O. Sequential read medians ranged from 0.623 GB/s at 256 KiB to 0.866 GB/s at
2 MiB, 0.895 GB/s at 4 MiB, and 0.908 GB/s at 256 MiB. Four concurrent 256 MiB
reads reached a 0.935 GB/s median. Results are in `results/storage/`.

Gemma packing used 2 MiB LZ4 chunks, grouped by model layer/operation. The
4.70 GB per-layer embedding tensor is stored as sequential vocabulary-row
bands so text inference can retrieve only the rows for its input tokens.

| Measure | Result |
|---|---:|
| Original tensor bytes | 10,246,357,958 |
| Original safetensors file | 10,246,621,918 |
| Compressed ModelVM bytes | 9,980,205,207 |
| Compression ratio | 1.0267:1 |
| Chunks | 5,388 |
| Packing plus exact verification | 156.4 s |
| Verified original tensors / row bands | 4,251 |

All reconstructed tensor hashes, shapes, and BF16 dtypes matched exactly.
LZ4 reduced storage by about 2.6%; the main benefit is decode speed, not ratio.

## First streamed inference

Input prompt: `The capital of France is` (token IDs `[2, 818, 5279, 529, 7001, 563]`).
The harness computed prompt logits and one autoregressive decode step with a
3.5 GiB layer warm-cache budget. All 35 text layers (3,726,683,206 bytes after
Gemma’s shared-KV projection sanitization) fit in that cache. Global text
parameters used another 832,835,072 bytes. The giant PLE table was not loaded;
only the selected 2 MiB row bands were fetched.

| Result | Original safetensors reference | ModelVM LZ4 |
|---|---:|---:|
| Elapsed including model setup, global parameters, prompt, and one decode step | 15.76 s | 14.22 s |
| Global parameter load | 1.66 s | 3.16 s |
| Prompt-pass layer preparation | 13.34 s | 10.31 s |
| Prompt-pass layer compute | 0.170 s | 0.134 s |
| Additional decode-step layer compute | 0.396 s | 0.356 s |
| Layer cache after prompt pass | 3.727 GB | 3.727 GB |
| MPS peak allocation | 4.57 GB | 4.57 GB |
| Process RSS high-water | 7.59 GB | 7.59 GB |

The ModelVM path matched every saved logit exactly in this run: maximum and
mean absolute logit error were 0, cosine similarity was 1, top-1 predictions
matched, and both next-token IDs matched (`9079`, then `236761`). Full logits
are in the sibling `.logits.npz` artifact. The next-token result is a tiny
correctness sample, not a quality evaluation.

The first ModelVM prompt pass read 3,798,026,471 compressed layer bytes and
decompressed 3,783,318,598 bytes across 2,061 chunk reads. The second decode
step hit all 35 warm layer entries: zero layer reads and zero layer
decompressions. It fetched 4,210,764 compressed bytes (two chunks) for the
selected PLE row data. This demonstrates the intended warm reuse for decoder
weights; the small selected-row PLE path remains separately accessed.

## What currently costs time

For the initial ModelVM prompt pass, measured layer-path stage totals were:

| Stage | Time |
|---|---:|
| File reads | 4.85 s |
| LZ4 decode plus SHA verification | 2.64 s |
| Tensor reconstruction and hashes | 0.33 s |
| MLX array construction/readiness | 0.63 s |
| Module update | 0.005 s |
| Layer compute | 0.134 s |

These are stage timers; small per-operation work and scheduler overhead remain
inside the surrounding layer-load wall time. The result indicates that array
construction/readiness and local reads still dominate cold prompt preparation.
The warmed decode layer weights do not return to compressed storage. One decode
step is too small a sample for stable tokens/sec claims.

The layer cache budget was 3.5 GiB and retained 3.727 GB (3.47 GiB) of layer
arrays, within budget. Including global text parameters, resident decompressed
parameters were approximately 4.56 GB. MPS peak allocation was 4.57 GB during
this run. The prior report of an 8.36 GB peak included evaluation of unused
lazy skeleton initializers; that was removed and the run repeated. Process RSS
high-water includes mapped checkpoint pages and was 7.59 GB.

## Reproducibility artifacts

- `results/gemma_e2b_first_inference.json` on the external SSD: token IDs,
  timings, memory, per-step cache metrics, and output comparison.
- `results/gemma_e2b_first_inference.logits.npz` on the external SSD: saved
  source-reference and ModelVM logits.
- `results/gemma_e2b_packing.json` and
  `results/gemma_e2b_exact_tensor_hashes.json` on the external SSD.
- `results/gemma_e2b_tensor_inventory.json` on the external SSD.
- `docs/gemma_e2b_layout.md`: tensor composition and operation mapping.
- `results/lz4_gate_a_repeatability.json`: five-run LZ4/zlib Gate A comparison.

## Limits and next step

The longer decode residency threshold search and its results are documented in
[`gemma_e2b_decode_search.md`](gemma_e2b_decode_search.md).

The inference test validates text-only streamed correctness on a short prompt.
It does not establish full-model resident performance, useful low-warm decode
throughput, multimodal behavior, or long-generation stability. It did not
exercise an external cache-policy sweep. Before trying a smaller warm budget,
profile per-layer array construction and add a true tensor-group warm cache;
the present layer-unit cache intentionally provides a simple first E2B path.
Do not extrapolate this short decode sample to E4B or larger variants.
