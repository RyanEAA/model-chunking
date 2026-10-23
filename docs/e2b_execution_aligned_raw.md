# Execution-aligned RAW mmap comparison

## Ten-trial result

Ten seeded, interleaved 32-token trials compared canonical chunked RAW mmap
with the execution-aligned RAW mmap layout at exactly 3,500,190,790 persistent
decoder bytes. Median throughput was 8.45 tok/s for canonical RAW mmap and
13.93 tok/s for execution-aligned RAW mmap, a 1.65x ratio. Saved comparisons
matched exact logits, top-1 IDs, and generated IDs. The aligned layout also
removed the measured split-tensor CPU staging copy; MLX still materialized
arrays, so this is not zero-copy GPU execution.

These are batch-specific results from the same-residency implementation
comparison. The selected operation groups, prompt, decoder budget, PLE cache,
verification mode, generated-token count, and decode window were held fixed.
The result does not establish an ordinary unmodified MLX-LM baseline.

The original external artifacts remain preserved under
`$MODELVM_DATA_ROOT/results/e2b_execution_aligned_raw/validated_3500/`.
The checked-in [sanitized per-trial CSV](../results/e2b_execution_aligned_raw/validated_3500/trials.csv)
exports throughput, token counts, actual decoder residency, execution order,
and correctness verdicts without prompt text, generated IDs, or logits. The
[evidence metadata](../results/e2b_execution_aligned_raw/validated_3500/evidence.json)
records sizes and SHA-256 checksums for the source summary, trial files,
reference-logit archive, group report, and pack manifests. The archive itself
is not copied into the release. See the accompanying
[methodology](../results/e2b_execution_aligned_raw/validated_3500/methodology.md)
and [export checksums](../results/e2b_execution_aligned_raw/validated_3500/SHA256SUMS).
The later [control refresh](e2b_aligned_control_2026-10-06.md) is a separate,
short two-point check and should not be substituted for the ten-trial result.

## Reproduction commands

Use the exact checkpoint revision and build the LZ4, canonical RAW, and
execution-aligned RAW packs as documented in the
[README](../README.md#install-and-run-the-supported-gemma-workflow). The
comparison runner is `modelvm.gemma_low_copy_benchmark`; its
`--representations mmap execution_mmap` options select canonical and aligned
RAW mmap. The checked-in selection config records the measured selection from
frontier point 0 and its source report checksum, so reproduction does not need
the full calibration report. It preserves the 3,500,190,790-byte reported
residency alongside a 3,500,203,078-byte selected-region logical manifest sum;
the 12,288-byte discrepancy is unresolved. `--tokens 32 --repeats 10
--fresh-repeats 3 --seed 48271` matches the historical trial setup. The
separate `modelvm.gemma_inference` CLI compares LZ4 and the original
safetensors path; it does not expose RAW mmap execution.

The trial CSV is historical evidence recovered from the saved run. The pack
commands and runner syntax were checked against source and CPU-only tests, but
were not executed during release preparation.

Mapped payload bytes are logical ranges requested by the process, not physical
SSD reads. Decoder residency is one component of application memory; process
RSS, MLX allocator counters, and swap are separate, overlapping measurements.
