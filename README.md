# Windowed EEG fidelity and runtime benchmark

**A Runtime Benchmark for Real-Time EEG Signal Processing** evaluates what happens
when an EEG viewer filters independently requested intervals. The sample contains
53 validated recordings from CHB-MIT, Sleep-EDF, HMC, CAP and BDSP. Repeated recordings
are grouped by subject.

- [Extended abstract and poster](<submission/ap016 Extended Abstract and Poster.pdf>).
- [Full manuscript](submission/revised_paper.pdf), [LaTeX source](paper.tex) and [references](references.bib).
- [Official-template abstract](<submission/p016 Abstract updated.pdf>) and [Word source](<submission/p016 Abstract updated.docx>).
- [Poster](Poster/poster.pdf).
- [Publication files](submission/README.md).
- [Results](experiments/FINDINGS.md) and [reproduction instructions](experiments/REPRODUCING_REVISION.md).

## What the measurements show

Real neighboring context reduces seam and band-power disagreement with a defined
reference. Clearing a library's input-length rule does not ensure that error stays
within a chosen tolerance. SciPy raises for short inputs; a causal fallback is an
application choice. Stateful causal filtering is evaluated against a one-pass reference.
Context extension and overlap-add convolution are separate methods.

Independent analytical spectra show substantial near-band-boundary leakage. Extra
Hann weighting is not uniformly detrimental. The estimator settings and target spectrum
need to be explicit.

The local viewer path gives 32.2 ms median and 32.4 ms p95 request-to-frame-proxy time.
It uses HTTP loopback in headless Chromium after warm-up, with EDF reads per request.
That is not a production-cloud or diagnostic-benefit result. Statistics use
dataset-specific subjects; repeated records and windows are not independent patients.

## Data and provenance

`experiments/results/revision/data_manifest.json` records hashes, EDF checks, source
levels and exclusions. Twenty-eight included files match complete published release
hashes. Local sleep prefixes and supplied BDSP excerpts are identified separately.
Raw EDFs and the BDSP archive are not included in the review package.

Outputs outside `experiments/results/revision/` are historical measurements of an
older configuration. The paper's current numbers come from that results folder.

## Historical submitted-configuration timing

The following pre-existing author note describes the older configuration and its
channel counts; it is retained for provenance, not used as a revised result:

> The measured worst-case p95 filter-plus-feature latency is 6.46 ms for 8-channel CHB-MIT and 1.63 ms for 2-channel Sleep-EDF, under the stated 16.7 ms refresh budget. These are direct per-window measurements for the checked-in benchmark methods, not concurrent ingestion or production-service latency claims.

The clinical EDF files are downloaded separately and are not redistributed. This project is source-available for inspection but is not open source. See [LICENSE](LICENSE); all rights are reserved.
