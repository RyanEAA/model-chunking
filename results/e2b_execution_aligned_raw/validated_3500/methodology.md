# Execution-aligned RAW mmap evidence

This export is a filtered projection of preserved source artifacts, not a reconstruction from prose. The source summary records 10 seeded interleaved same-process trials per representation and three fresh-process trials per representation (26 total). Throughput is measured over generated steps 5 onward; the request was 32 tokens and the source records 28 steady decode tokens per trial.

The workload is identified without exporting prompt text. The measured selection config records 304 selected operation groups and 3,500,190,790 persistent decoder bytes. Its provenance includes the source group-report and execution-pack manifest checksums. The selected logical-byte sum in that manifest differs by 12,288 bytes; the export preserves the report value and records the manifest value separately.

`trials.csv` contains execution order, process class, representation, throughput, token counts, actual measured residency, and correctness verdicts where the source comparison provides them. The first trial is the comparison reference and is labeled accordingly. All later source comparisons record exact logits, top-1, and generated-token agreement. No prompt text, generated IDs, full logits, weights, or large traces are included. `evidence.json` lists source artifact paths, byte sizes, and SHA-256 checksums. The external originals were left untouched.
