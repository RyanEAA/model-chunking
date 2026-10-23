"""Common throughput and bytes-moved calculations for ModelVM experiments."""

from __future__ import annotations


def seconds_for_bytes(byte_count: int, bandwidth_bytes_per_second: float) -> float:
    if byte_count < 0 or bandwidth_bytes_per_second <= 0:
        raise ValueError("byte_count must be nonnegative and bandwidth must be positive")
    return byte_count / bandwidth_bytes_per_second


def streaming_lower_bounds(
    cold_bytes_per_token: int,
    decompressed_bytes_per_token: int,
    storage_bandwidth_gbps: float,
    decompression_bandwidth_gbps: float,
) -> dict[str, float]:
    """Return isolated storage/decode lower bounds using decimal GB/s."""
    storage = seconds_for_bytes(cold_bytes_per_token, storage_bandwidth_gbps * 1e9)
    decode = seconds_for_bytes(decompressed_bytes_per_token, decompression_bandwidth_gbps * 1e9)
    return {
        "minimum_seconds_per_token_from_storage_bandwidth": storage,
        "minimum_seconds_per_token_from_decompression_bandwidth": decode,
        "best_case_seconds_per_token_if_stages_overlap": max(storage, decode),
        "serial_storage_plus_decompression_seconds_per_token": storage + decode,
    }


def bytes_moved_per_generated_token(
    cold_storage_bytes: int,
    decompressed_bytes: int,
    logical_hot_bytes: int,
    generated_tokens: int,
) -> dict[str, float]:
    if generated_tokens <= 0:
        raise ValueError("generated_tokens must be positive")
    return {
        "cold_storage_bytes_per_token": cold_storage_bytes / generated_tokens,
        "decompressed_bytes_per_token": decompressed_bytes / generated_tokens,
        "logical_hot_bytes_per_token": logical_hot_bytes / generated_tokens,
        "bytes_moved_per_generated_token": (
            cold_storage_bytes + decompressed_bytes + logical_hot_bytes
        ) / generated_tokens,
    }
