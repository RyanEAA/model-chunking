# AirLLM and ModelVM: architecture and performance comparison

AirLLM is important prior art: it already demonstrates model execution by streaming
weights with low accelerator residency. ModelVM's research question is therefore how
to retain that small active parameter set while improving repeated-pass throughput,
reuse, and overlap. AirLLM behavior below is based on its current upstream README and
implementation; hardware performance claims require same-machine measurements.
The upstream links below point to mutable `main` and were reviewed on 2026-09-28;
pin a release or commit for any numerical head-to-head comparison.

## What AirLLM already solves

- **Layer sharding:** AirLLM prepares a layer-wise checkpoint directory. The PyTorch
  implementation builds the model on the `meta` device, then attaches hooks to
  embeddings, decoder blocks, final norm, and output head. The layer loader opens the
  corresponding layer shard (normally a `.safetensors` file) and reads its tensor
  state before the layer runs.
- **Low accelerator residency:** a streamed module is copied to the execution device
  immediately before its forward and its parameters are returned to `meta` afterward.
  In the ordinary dense path, that means approximately one decoder module's weights
  actively on the accelerator, with model buffers and configured resident modules as
  exceptions. With prefetch enabled, one following module may additionally be held in
  host memory while it is loaded.
- **Prefetch:** the PyTorch path can submit the next sequential layer load to a worker
  thread while the current module computes. The next module's pre-hook waits on that
  future if it has not completed. Upstream documents prefetch for the AirLLMLlama2
  wrapper; the current base implementation uses a single worker. When CUDA is active,
  small enough prefetched layer states may be pinned in host memory. Prefetch is disabled
  with the optional bitsandbytes compression path.
- **Apple Silicon:** upstream documents an Apple Silicon path requiring both MLX and
  PyTorch. It uses a separate MLX implementation rather than the CUDA/PyTorch hook
  path. The default layered MLX generation loop loads the embedding and each decoder
  layer, evaluates the operation with `mx.eval`, then releases it before continuing.
  Its autoregressive token loop reloads the embedding and each layer on later tokens.
  `test_nonlayered=True` retains layers as a debugging mode, so measurements must use
  the default streaming setting.
- **Storage granularity:** the normal streamed module is read from its layer-specific
  checkpoint file. During checkpoint preparation, AirLLM splits tensors from indexed
  sharded or single-file safetensors / PyTorch checkpoints into layer-wise shards.
  At inference, the loader reads that layer file; the safetensors expert-streaming path
  can seek selected tensor keys within a layer shard and load routed MoE experts.
  The operating system may satisfy repeated file reads from page cache; a logical read
  is not necessarily physical SSD traffic.
- **Compression:** AirLLM offers optional block-wise 4-bit and 8-bit weight
  quantization through bitsandbytes; its current README also mentions FP8 and some
  model-specific compressed-tensors support. These are quantized weight formats,
  rather than a general-purpose lossless parameter codec.
- **Special cases:** tied embeddings and selected resident modules may remain loaded.
  AirLLM also has a file-mapped host path for very large lookup tables. Sparse MoE
  expert streaming changes the unit of work from a whole layer to selected experts.

## Where AirLLM appears bandwidth-bound

- Dense autoregressive generation revisits every decoder layer for each token. The
  streamed layer's weights are evicted after use, so later token passes reload and
  place them again unless a resident exception applies. The source does not provide a
  persistent general warm cache of decompressed dense weights across token passes.
- Sequential prefetch overlaps loading the next module with current compute, but the
  next pre-hook blocks if the future is unfinished. Any unhidden load/decode/copy time
  is therefore on the critical path. A single next-layer worker also limits lookahead.
- Optional AirLLM 4-bit/8-bit storage compression reduces bytes but is quantization,
  and upstream disables prefetch with this mode. The lossless speed/ratio trade-off
  for general codecs is not reported by the project.
- The PyTorch accelerator path loads a whole module at a time (except expert subsets),
  which can leave part of the available memory unused when the next layers would fit.
  A current source review found sequential one-module hooks; broader residency should
  be measured against a pinned commit/version because upstream is evolving.
- In the MLX path, explicit `mx.eval` materializes work at each layer boundary. That
  is a clear synchronization point. In the PyTorch path, pre-hook future waits and
  device placement are synchronization boundaries; CUDA prefetch uses pinned memory
  only when the layer-size threshold is met. The exact transfer/copy behavior depends
  on backend and tensor placement. Apple Silicon MLX does not use that CUDA prefetch
  path, so its load/evaluate/delete cycle is sequential in the inspected loop.
- Safetensors files are opened and tensors materialized on each layer invocation.
  The OS page cache can avoid physical device access while still paying file-read,
  tensor allocation, and host-to-device placement costs. These must be measured
  separately rather than inferred from API-level bytes alone.

These are source-based bottleneck hypotheses, not claims about measured AirLLM speed.
Model size, OS caching, checkpoint format, sequence length, batch size, backend,
device memory, and model architecture can materially change results.

## Where ModelVM differs

1. **Throughput is the objective.** A bounded working set is necessary, not sufficient.
   Compare tokens/sec and first-token latency at each memory budget.
2. **Chunks and windows are explicit.** Plan multiple consecutive chunks against the
   hot budget, and keep a separate warm cache for decompressed reuse across passes.
3. **Cold storage remains lossless.** The zlib pack is a correctness reference. Codec
   choice follows effective delivery time (compressed bytes read plus decode cost),
   without quantization or inference-time recompression.
4. **Three stages are measured separately.** Storage read, CPU decode, and model
   compute have independent queues so we can test overlap rather than assume it.
5. **Reuse is a first-class metric.** Record compressed cold bytes, decoded bytes,
   logical hot bytes, cache hits/misses, evictions, promotions, and reloads per token.
6. **Policies have a bound.** FIFO and LRU are online baselines; Belady/next-use over a
   known trace estimates an upper bound. A reload-cost-aware next-use score is also
   simulated to test whether unequal storage/decode costs change retention choices.

## Measurements we need

- Benchmark AirLLM and ModelVM on the same small checkpoint, same dtype and prompt,
  same generated-token count, same storage, and documented accelerator-memory limits.
- Report time-to-first-token, steady-state tokens/sec, accelerator utilization when
  available, and accelerator wait time for parameters.
- Separate logical bytes requested from physical storage traffic. Account for the
  macOS page cache and run both warm-cache and controlled cold-cache cases where
  possible.
- Measure file read, decompression, CPU-to-MPS/MLX placement, model compute, and
  scheduling independently. An initial CPU-to-MPS copy and reusable-buffer
  microbenchmark is recorded in `streaming_benchmarks.md`; profile representative
  model layers and allocator reuse before considering custom Metal work. Apple's
  shared Metal storage is a hardware capability, while PyTorch's tested
  `torch.from_file` interface creates CPU tensors only.
- Sweep hot working sets (128 MB through 4 GB where the model and hardware allow),
  warm-cache capacity, and execution-window size. Plot the resulting throughput vs.
  working-set Pareto curve.
- Repeat the full layer/chunk traversal for many generated tokens. Report cold
  compressed bytes/token, decoded bytes/token, active bytes/token, reload distance,
  warm reuse rate, and steady-state latency.
- Compare serial, one-worker prefetch, three-stage pipeline, windowed residency,
  windowed plus warm cache, and an AirLLM-style one-layer stream. Include peak active
  model bytes and peak process RSS; do not infer one from the other.

## Upstream sources

- [AirLLM README: model splitting, compression, prefetch options, and macOS setup](https://github.com/lyogavin/airllm#readme)
- [AirLLM PyTorch layer hooks and weight loading](https://github.com/lyogavin/airllm/blob/main/air_llm/airllm/airllm_base.py)
- [AirLLM safetensors layer and expert loading](https://github.com/lyogavin/airllm/blob/main/air_llm/airllm/utils.py)
- [AirLLM Apple Silicon MLX generation path](https://github.com/lyogavin/airllm/blob/main/air_llm/airllm/airllm_llama_mlx.py)

The upstream README says AirLLM targets one decoder layer on the accelerator at a
time for its ordinary dense streaming path; tied embeddings, resident modules, MoE
expert loading, host-resident lookup tables, and newer model-specific paths change
the exact working set. AirLLM's published low-memory capability is established prior
art. The open question for ModelVM is whether persistent warm reuse and deeper
read/decode/compute overlap improve speed at the same working-set budget.
