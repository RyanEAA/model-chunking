"""ModelVM: lossless, chunked model parameter storage experiments.

The storage packer depends on PyTorch; benchmark-only modules remain importable in
environments where PyTorch is not installed.
"""

__all__ = ["pack_state_dict", "PackedModel"]


def __getattr__(name):
    if name in __all__:
        from .format import pack_state_dict, PackedModel
        return {"pack_state_dict": pack_state_dict, "PackedModel": PackedModel}[name]
    raise AttributeError(name)
