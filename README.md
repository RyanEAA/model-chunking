# ModelVM

ModelVM explores streaming model parameters as independently stored assets with
explicit residency and memory budgets. This first milestone implements only the
generic lossless pack format and selective tensor reconstruction.

## Milestone 1 format

`pack_state_dict` writes a `manifest.json` and zlib-compressed `.mvmc` chunks.
Tensor byte ranges can share a chunk, and a tensor may span chunks. The manifest
records tensor names, shape, dtype, element count, byte length, SHA-256, and
chunk slices. Each chunk records its compressed/decompressed sizes, checksum,
codec, and tensor parts. `PackedModel.load_tensor(name)` reads and verifies only
the chunks referenced by that tensor.

The bytes are taken from a contiguous CPU view reinterpreted as `uint8`, without
converting the tensor's dtype. Reconstruction validates both the chunk and
tensor SHA-256, then restores the original dtype and shape. This is a storage
format baseline; it does not yet implement a residency manager or inference.

## Use

Install PyTorch and the development extra, then:

```python
from modelvm import pack_state_dict, PackedModel

pack_state_dict(model.state_dict(), "model.mvm", chunk_size_bytes=64 * 1024 * 1024)
packed = PackedModel("model.mvm")
weight = packed.load_tensor("layer.weight")
```

Packing is an offline operation whose input state_dict is already resident in
memory. The future inference path must read chunks on demand through a cold-store
interface and enforce budgets in a bounded cache; it must not call `load_tensor`
on every parameter up front and retain all returned tensors.

## Development

```sh
python -m pip install -e '.[dev]'
python -m pytest
```

The initial codec uses Python's standard-library zlib to keep the dependency and
disk footprint small. LZ4/Zstandard and reversible transforms belong to the
compression benchmark milestone and will be measured before selection.
