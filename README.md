# Point review benchmark

A small integration test for sports video ingestion and point review. It checks that an approved public recording is actually decodable and keeps all video on the ephemeral test machine. This repository contains no recordings, private application code, credentials or model weights.

Run the unit tests with Python 3.12 using `python3 -m unittest`. The manual integration job requires the owner to supply two distinct authorized recording identifiers via the BENCHMARK_RECORDING and VALIDATION_RECORDING Actions secrets. Inputs must be available to an anonymous visitor of the official public player or public Telegram channel. No account session, access challenge handling, location overrides or playback protection removal are supported.

The run uses a single standard Linux runner with no persistent cache, artifacts or scheduled jobs. No original, thumbnail, media address, frame, player name, account identifier or trained model is published. Only aggregate test diagnostics are printed. A failed gate does not count as a successful import.

## What is measured

The unit of evaluation is one disputed correspondence of a moving image feature. This experiment does not identify a ball, score points, adjudicate a real rally or evaluate a physical device. A flow track can be on a moving player, a racket or a graphic. Direction changes and distractors make motion extrapolation and visual similarity disagree.

1. Decode complete recordings on the runner. Resize to a width of 480 pixels, exclude title bands when choosing corners and skip abrupt scene changes. Use five-frame windows with no overlapping frames.
2. Hide frames 3 and 4. Two methods predict where a moving point from frame 2 is in frame 5. The first assumes constant velocity. The second matches an 11×11 patch around the projection.
3. Use a separate offline pass with all five frames for pseudo-labels. Require bidirectional optical flow consistency, at least four pixels of separation between proposals and exactly one proposal within three pixels of the reference. These conditions select a diagnostic subset. Success on it cannot be extrapolated to all tracks or matches.
4. Fit a regularized logistic selector on the first clip only. Feature normalization is frozen before evaluation. Reject duplicate identifiers and substantial exact overlap of sampled thumbnail hashes. The operator must also check that the source games differ.
5. On the other clip report both original methods, the trained selector, fixes and regressions. Show the first training disagreement regardless of outcome. The second clip is a development check, not an independent season benchmark. Never deploy the model automatically.

No human judgments are implied. The measured errors refer to the optical-flow proxy. The controlled gap is artificial even when both source recordings are real.
