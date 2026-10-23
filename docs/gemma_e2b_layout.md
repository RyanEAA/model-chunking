# Gemma 4 E2B checkpoint layout

## Source and architecture

The experiment uses the original base repository `google/gemma-4-E2B`, pinned at
revision `d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f`. The checkpoint contains
BF16 safetensors. The repository includes the text model plus audio and vision
components; the text-only benchmark will not send multimodal inputs.

The configuration declares `Gemma4ForConditionalGeneration`, a 35-layer text
stack with hidden size 1536, 8 attention heads, 1 KV head, shared KV in the final
20 layers, sliding-window and full-attention layer types, and a 6144 base MLP
width. The double-wide MLP makes the later shared-KV blocks wider. It also has a
large per-layer embedding input with vocabulary size 262144 and width 256 for
each decoder layer.

## Stored weights

The source safetensors file is 10,246,621,918 bytes. Its tensor payload is
10,246,357,958 bytes across 2,011 original tensor names. The full shape, dtype,
parameter count, byte count, and source module name for every tensor are in the
external inventory at
`$MODELVM_DATA_ROOT/results/gemma_e2b_tensor_inventory.json`.

| Component | Tensor payload bytes |
| --- | ---: |
| Embedding category (token, audio, and vision embedding tensors) | 812,384,256 |
| Per-layer embedding category (main table, per-layer gates, and norms) | 4,725,253,120 |
| Language attention | 594,585,600 |
| Language MLP | 3,114,270,720 |
| Language normalization | 433,664 |
| Other parameters (includes per-layer projections) | 55,050,310 |
| Audio tower | 609,650,176 |
| Vision tower | 334,730,112 |

The dominant structure is
`model.language_model.embed_tokens_per_layer.weight`, BF16 shape
`[262144, 8960]`, 4,697,620,480 bytes. It contains 35 adjacent 256-wide layer
embeddings for each vocabulary item. Loading it as one ordinary tensor would
defeat selective residency. The ModelVM manifest stores it as sequential,
row-contiguous bands of at most 2 MiB while preserving a logical alias with the
original shape, dtype, and SHA-256. A token-row request can therefore retrieve
the band containing that token without reading the whole table.

Other execution-sized examples include the 805,306,368-byte token embedding
table and 37,748,736-byte wide MLP projection tensors. ModelVM preserves all
source tensor dtypes and bytes; it performs no quantization, pruning, or casting.

## Execution alignment

Language-model tensor groups follow decoder layer and operation names when the
source names expose them: Q, K, V, attention output, MLP gate, MLP up, MLP down,
and normalization. Per-layer gate/projection weights remain with their decoder
layer. The PLE table is grouped by contiguous vocabulary rows because runtime
access begins with token lookup and this layout supports small exact row reads.
Audio and vision tensors remain independently represented in the generic
manifest, but they are not required for the initial text-only prompt.

The original checkpoint and packed representation both live on the external
SSD. The packed manifest declares LZ4 on every chunk, and the exact per-tensor
hash verification report is at
`$MODELVM_DATA_ROOT/results/gemma_e2b_exact_tensor_hashes.json`.
