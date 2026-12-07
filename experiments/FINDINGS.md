# What the benchmark measured

The study evaluates windowed EEG filtering, band-power fidelity and request cost.
The numbers below come from `results/revision/`. Outputs elsewhere are historical
measurements of an older configuration. SciPy raises for short inputs; switching
to causal filtering is an application policy.

## Validated sample

63 candidates: 53 included, 10 excluded. Repeated records are averaged within subject.

| Dataset | Recordings | Subjects | Hz | Complete-release hash matches |
|---|---:|---:|---:|---:|
| CHB-MIT | 15 | 12 | 256 | 15 |
| Sleep-EDF | 10 | 8 | 100 | 8 |
| HMC | 9 | 9 | 256 | 5 |
| CAP | 2 | 2 | 512 | 0 |
| BDSP | 17 | 15 | 256 | 0 |

All original 18 files match published hashes. Three invalid BDSP entries,
four payload-inconsistent sleep files and three duplicate files/prefixes are excluded.
Local sleep prefixes and supplied BDSP excerpts have explicit provenance limits.
Unrelated EDFs were not used. The 46 groups are dataset-specific subjects, not a
representative pooled clinical cohort.

## A valid call can miss the error target

For 202 coefficients, configured SciPy padding is 606 and minimum valid input 607.
At 512 Hz, 0.09375 s per-side context permits the call but gives 0.199 µV worst RMSE;
0.25 s is the smallest tested context passing both 0.1 µV and 1% normalized RMSE.
At 200 Hz with 52 coefficients, the valid zero-context call gives 0.997 µV worst
error, while 0.125 s passes. Targets are engineering choices, not clinical thresholds.
See `context_requirements.csv` for all rate/coefficient configurations.

## Paired subject results: two-second context example

8 s windows; ±50 ms seam error; 2 s seam-centered features. Channels/intervals are
averaged within record, then records within subject. All 20 context/dataset contrasts
are exploratory, Holm-adjusted within each outcome family.

| Dataset | Naive seam RMSE (µV) | Reduction 95% CI (µV) | Holm p | Naive feature error (pp) |
|---|---:|---:|---:|---:|
| CHB-MIT | 23.53 | [19.08, 28.51] | 0.00781 | 3.74 |
| Sleep-EDF | 14.01 | [11.69, 16.61] | 0.06250 | 6.17 |
| HMC | 5.80 | [4.73, 6.84] | 0.04688 | 3.94 |
| CAP | 3.80 | [3.49, 4.11] | 1.00000 | 1.13 |
| BDSP | 14.04 | [9.58, 19.21] | 0.00122 | 3.21 |

All five context-residual dataset means are below 0.001 µV and 0.001 pp.
Sleep-EDF does not cross 0.05 after adjustment; CAP has two subjects and is descriptive.
Complete-release sensitivity preserves large absolute reductions and their direction,
not universal significance. Annotated checks cover four seizure onsets and 90 scored
sleep epochs; they assess QEEG feature agreement, not detector accuracy. True-record
edge profiles use 250 ms bins. A convention-based reference cannot establish unknown
physiological continuation outside the file.

## Alternatives and independent spectral truth

Stateful causal blocks match one-pass filtering; equivalent FIR overlap-add matches
two-pass zero phase. MNE’s matched API agrees exactly but shares SciPy primitives.
Delay compensation retains one-pass magnitude and requires timestamp/lookahead
semantics. BCILAB/commercial systems were not executed.

Welch/multitaper are compared with analytical A²/2 powers. Near-boundary tones yield
maximum per-band errors about 10.5/11.9 pp. Extra Hann weighting is not uniformly
detrimental. Exact estimator controls, nineteen retained DPSS tapers and band-endpoint
integration are documented. The isolated notch’s −120 dB clipping floor is not precision.

## Repeated warm DSP requests

| Dataset | Median of recording medians (ms) | Worst recording p95 (ms) | Maximum (ms) |
|---|---:|---:|---:|
| CHB-MIT | 1.95 | 2.35 | 3.70 |
| Sleep-EDF | 1.13 | 1.38 | 5.65 |
| HMC | 1.95 | 2.10 | 7.64 |
| CAP | 1.05 | 1.28 | 1.38 |
| BDSP | 1.96 | 2.37 | 6.28 |

DSP: 4,770 requests, five warm-ups per record, three repetitions of thirty calls,
up to four actual channels, allocation included, EDF access excluded. Scaling times
filtering alone on independent synthetic channels; framework timings are FIR-only.

Local browser path: 32.2 ms median, 32.4 ms p95,
32.5 ms maximum. EDF access median 13.4 ms;
filtering median 1.50 ms. Sixty requests follow five warm-ups.
Two headless Chromium animation-frame callbacks are a frame-progress proxy, not
physical display latency. Warm caches, loopback, one CPU and sequential requests
limit generalization. Production-cloud performance and diagnostic benefit are untested.

See [the reproduction instructions](REPRODUCING_REVISION.md) for the inputs, commands,
and saved measurements used in the benchmark.
