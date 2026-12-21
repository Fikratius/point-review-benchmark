# Point review benchmark

A small integration test for sports video ingestion and point review. It checks that an approved public recording is actually decodable and keeps all video on the ephemeral test machine. This repository contains no recordings, private application code, credentials or model weights.

Run the unit tests with Python 3.12 using `python3 -m unittest`. The manual integration job requires the repository owner to supply a public VK video identifier via the BENCHMARK_RECORDING Actions secret, after confirming rights to process that recording. The input must be available to an anonymous visitor of the official embedded player. No account session, access challenge handling, location overrides or playback protection removal are supported.

The run uses a single standard Linux runner with no persistent cache, artifacts or scheduled jobs. No original, thumbnail, media address, frame, player name, account identifier or trained model is published. Only aggregate test diagnostics are printed. A failed gate does not count as a successful import.
