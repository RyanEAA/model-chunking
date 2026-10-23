import importlib.util

import numpy as np
import pytest
import torch

from modelvm.backends import ExecutionBackend, MLXBackend, TorchMPSBackend
from modelvm.backend_benchmark import ArrayLRU, _select_mlx_pins
from modelvm.transformer_benchmark import TransformerBlockRunner


def test_backend_protocol_implementations_exist():
    assert issubclass(TorchMPSBackend, ExecutionBackend)
    assert issubclass(MLXBackend, ExecutionBackend)


def test_reload_cost_residency_knapsack_respects_budget_and_maximizes_value():
    sizes = {"a": 6 * 1024, "b": 4 * 1024, "c": 5 * 1024}
    costs = {"a": 8.0, "b": 5.0, "c": 7.0}
    selected = _select_mlx_pins("reload_cost_residency", list(sizes), sizes,
                                10 * 1024, costs)
    assert selected == {"a", "b"}
    assert sum(sizes[name] for name in selected) <= 10 * 1024


def test_mlx_cost_aware_eviction_retains_higher_reload_cost_entry():
    cache = ArrayLRU(2, policy="cost_aware", reload_costs={"cheap": 1, "costly": 10})
    cache.put("cheap", object(), 1)
    cache.put("costly", object(), 1)
    cache.put("new", object(), 1)
    assert "costly" in cache.items
    assert cache.used <= cache.budget


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
@pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="optional MLX dependency")
def test_mlx_materialization_preserves_fp16_parameter_bytes():
    backend = MLXBackend(512, torch.zeros((1, 2, 512), dtype=torch.float16), seq_len=2)
    tensor = torch.arange(1024, dtype=torch.float16).reshape(32, 32)
    expected = np.ascontiguousarray(tensor.numpy()).tobytes()
    value, _ = backend.materialize_parameter("weight", tensor)
    assert np.ascontiguousarray(np.array(value)).tobytes() == expected


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
def test_torch_mps_backend_requires_and_wraps_mps_runner():
    runner = TransformerBlockRunner(512, torch.device("mps"))
    backend = TorchMPSBackend(runner)
    assert backend.memory_stats()["mps_current_allocated_bytes"] >= 0
    with pytest.raises(ValueError):
        TorchMPSBackend(TransformerBlockRunner(512, torch.device("cpu")))
