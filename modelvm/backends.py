"""Small execution-backend boundary for placement, operation execution and stats."""
from __future__ import annotations

from abc import ABC, abstractmethod
import time

import numpy as np
import torch


class ExecutionBackend(ABC):
    name: str

    @abstractmethod
    def materialize_parameter(self, name: str, host_tensor):
        """Make a reconstructed host parameter usable by this executor."""

    @abstractmethod
    def execute_operation(self, operation, parameters: dict, pass_index: int,
                          events, stats):
        """Execute one transformer operation using executor-ready parameters."""

    @abstractmethod
    def synchronize(self): ...

    @abstractmethod
    def memory_stats(self) -> dict: ...


class TorchMPSBackend(ExecutionBackend):
    """Adapter over the existing PyTorch transformer-block runner."""

    name = "torch_mps"

    def __init__(self, runner):
        if runner.device.type != "mps":
            raise ValueError("TorchMPSBackend requires an MPS TransformerBlockRunner")
        self.runner = runner
        self.last_materialization = {"copy_seconds": 0.0, "synchronize_seconds": 0.0}
        self.synchronize_seconds = 0.0

    def materialize_parameter(self, name: str, host_tensor):
        began = time.perf_counter()
        value = host_tensor.to("mps")
        copied = time.perf_counter()
        self.synchronize()
        ended = time.perf_counter()
        self.last_materialization = {
            "copy_seconds": copied - began,
            "synchronize_seconds": ended - copied,
        }
        return value, ended - began

    def execute_operation(self, operation, parameters: dict, pass_index: int,
                          events, stats):
        self.runner.execute(operation, {}, events, pass_index, stats,
                            preloaded_mps=parameters)

    def synchronize(self):
        began = time.perf_counter()
        torch.mps.synchronize()
        self.synchronize_seconds += time.perf_counter() - began

    def memory_stats(self) -> dict:
        return {
            "mps_current_allocated_bytes": torch.mps.current_allocated_memory(),
            "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory(),
        }


class MLXBackend(ExecutionBackend):
    """MLX execution adapter; MLX owns unified-memory arrays and evaluates lazily."""

    name = "mlx"

    def __init__(self, hidden: int, input_tensor: torch.Tensor, seq_len: int = 32):
        try:
            import mlx.core as mx
        except ImportError as exc:
            raise RuntimeError("MLX backend requires the optional 'mlx' package") from exc
        self.mx = mx
        self.last_materialization = {"array_build_seconds": 0.0,
                                    "evaluation_seconds": 0.0,
                                    "synchronize_seconds": 0.0}
        self.synchronize_seconds = 0.0
        self.hidden = hidden
        self.heads = max(1, hidden // 64)
        self.head_dim = hidden // self.heads
        mx.set_default_device(mx.gpu)
        self.input = self._from_torch(input_tensor)
        self.mask = mx.array(np.triu(np.ones((seq_len, seq_len), dtype=np.bool_), k=1))
        self.context = {}
        self.synchronize()

    def _from_torch(self, tensor: torch.Tensor):
        # NumPy exposes the exact CPU tensor bytes; mx.array creates an MLX-owned
        # array. It is deliberately timed and is not described as zero-copy.
        return self.mx.array(np.ascontiguousarray(tensor.detach().cpu().numpy()))

    def materialize_parameter(self, name: str, host_tensor: torch.Tensor):
        began = time.perf_counter()
        array = self._from_torch(host_tensor)
        created = time.perf_counter()
        self.mx.eval(array)
        evaluated = time.perf_counter()
        self.synchronize()
        elapsed = time.perf_counter() - began
        self.last_materialization = {
            "array_build_seconds": created - began,
            "evaluation_seconds": evaluated - created,
            "synchronize_seconds": time.perf_counter() - evaluated,
        }
        return array, elapsed

    def reset(self):
        self.context = {"hidden": self.input}

    def execute_operation(self, operation, parameters: dict, pass_index: int,
                          events, stats):
        mx = self.mx
        weights = {
            (name.split(".", 1)[1] if name.startswith("block") and
             name.split(".", 1)[0][5:].isdigit() else name): value
            for name, value in parameters.items()
        }
        state = self.context
        started = time.perf_counter()
        kind = operation.name
        if kind == "norm1":
            state["normalized"] = self._rms_norm(state["hidden"], weights["norm1.weight"])
        elif kind == "qkv":
            x = state["normalized"]
            shape = (1, x.shape[1], self.heads, self.head_dim)
            state["q"] = mx.transpose(self._linear(x, weights["q.weight"]).reshape(shape), (0, 2, 1, 3))
            state["k"] = mx.transpose(self._linear(x, weights["k.weight"]).reshape(shape), (0, 2, 1, 3))
            state["v"] = mx.transpose(self._linear(x, weights["v.weight"]).reshape(shape), (0, 2, 1, 3))
        elif kind in {"q", "k", "v"}:
            x = state["normalized"]
            shape = (1, x.shape[1], self.heads, self.head_dim)
            key = kind + ".weight"
            state[kind] = mx.transpose(
                self._linear(x, weights[key]).reshape(shape), (0, 2, 1, 3))
        elif kind == "attention_o":
            q, k, v = state["q"], state["k"], state["v"]
            scores = mx.matmul(q.astype(mx.float32),
                               mx.transpose(k.astype(mx.float32), (0, 1, 3, 2))) / self.head_dim**0.5
            scores = mx.where(self.mask[None, None, :, :], -float("inf"), scores)
            attention = mx.softmax(scores, axis=-1).astype(v.dtype)
            attended = mx.matmul(attention, v)
            attended = mx.transpose(attended, (0, 2, 1, 3)).reshape(state["hidden"].shape)
            state["hidden"] = state["hidden"] + self._linear(attended, weights["o.weight"])
        elif kind == "norm2":
            state["normalized"] = self._rms_norm(state["hidden"], weights["norm2.weight"])
        elif kind == "mlp":
            x = state["normalized"]
            gate = self._linear(x, weights["gate.weight"])
            up = self._linear(x, weights["up.weight"])
            silu = gate / (1 + mx.exp(-gate))
            product = silu * up
            state["hidden"] = state["hidden"] + self._linear(product, weights["down.weight"])
        elif kind == "mlp_gate":
            gate = self._linear(state["normalized"], weights["gate.weight"])
            state["mlp_gate"] = gate / (1 + mx.exp(-gate))
        elif kind == "mlp_up":
            state["mlp_up"] = self._linear(state["normalized"], weights["up.weight"])
        elif kind == "mlp_down":
            product = state.pop("mlp_gate") * state.pop("mlp_up")
            state["hidden"] = state["hidden"] + self._linear(
                product, weights["down.weight"])
        else:
            raise ValueError(f"Unknown transformer operation: {kind}")
        if kind in {"q", "k", "v", "mlp_gate", "mlp_up"}:
            mx.eval(state["mlp_gate"] if kind == "mlp_gate" else
                    state["mlp_up"] if kind == "mlp_up" else state[kind])
        else:
            mx.eval(*[v for v in state.values() if hasattr(v, "shape")])
        self.synchronize()
        ended = time.perf_counter()
        stats["compute_seconds"] += ended - started
        events.add("transformer_compute", kind, started, ended, pass_index=pass_index,
                   backend=self.name)

    def output(self):
        self.synchronize()
        return np.array(self.context["hidden"])

    def synchronize(self):
        began = time.perf_counter()
        self.mx.synchronize()
        self.synchronize_seconds += time.perf_counter() - began

    def memory_stats(self) -> dict:
        return {
            "mlx_active_bytes": self.mx.get_active_memory(),
            "mlx_peak_bytes": self.mx.get_peak_memory(),
            "mlx_cache_bytes": self.mx.get_cache_memory(),
        }

    def _linear(self, value, weight):
        return self.mx.matmul(value, self.mx.transpose(weight, (1, 0)))

    def _rms_norm(self, value, scale):
        mx = self.mx
        value32 = value.astype(mx.float32)
        variance = mx.mean(mx.square(value32), axis=-1, keepdims=True)
        return (value32 * mx.rsqrt(variance + 1e-5)).astype(value.dtype) * scale
