# AirLLM and ModelVM: architecture and performance comparison

AirLLM is important prior art: it already demonstrates model execution by streaming
weights with low accelerator residency. ModelVM's research question is therefore how
to retain that small active parameter set while improving repeated-pass throughput,
reuse, and overlap. AirLLM behavior below is based on its current upstream README and
implementation; hardware performance claims require same-machine measurements.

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
  future if it has not completed. Upstream notes that prefetch support is limited to
  particular model wrappers, and disables it when its optional compression mode is
  enabled.
- **Apple Silicon:** upstream documents an Apple Silicon path requiring both MLX and
  PyTorch. It uses a separate MLX implementation rather than the CUDA/PyTorch hook
  path. The MLX generation loop loads the embedding and each layer, evaluates the
  operation with `mx.eval`, and releases the layer before continuing. In its token
  loop it loads those weights again on subsequent generated tokens.
- **Storage granularity:** the normal streamed module is read from its layer-specific
  checkpoint file. The safetensors expert-streaming path can seek individual tensor
  keys from a layer file, so it can load selected MoE experts rather than the full
  layer. The operating system may satisfy repeated file reads from page cache; a
  logical read is not necessarily physical SSD traffic.
- **Compression:** AirLLM offers optional block-wise 4-bit and 8-bit weight
  quantization through bitsandbytes, which is lossy and outside ModelVM's constraints.
  It is not a general-purpose lossless parameter codec.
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
  device placement are synchronization boundaries; exact host-to-device behavior
  depends on backend and tensor placement.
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
   known trace estimates the best possible cache replacement for that trace.

## Measurements we need

- Benchmark AirLLM and ModelVM on the same small checkpoint, same dtype and prompt,
  same generated-token count, same storage, and documented accelerator-memory limits.
- Report time-to-first-token, steady-state tokens/sec, accelerator utilization when
  available, and accelerator wait time for parameters.
- Separate logical bytes requested from physical storage traffic. Account for the
  macOS page cache and run both warm-cache and controlled cold-cache cases where
  possible.
- Measure file read, decompression, CPU-to-MPS/MLX placement, model compute, and
  scheduling independently. Establish whether PyTorch CPU-to-MPS tensor placement
  copies data, and measure reusable-buffer alternatives before considering custom
  Metal work.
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
