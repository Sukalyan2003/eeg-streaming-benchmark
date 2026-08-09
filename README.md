# Windowed EEG Benchmark

This repository contains the experiments and manuscript draft titled *A Correctness and Runtime Benchmark for
Windowed Real-Time EEG Signal Processing: Phase, Windowing, and Spectral Estimation*.

It is a classical signal-processing study with no machine learning. The core question is what
breaks when standard EEG DSP is applied window-by-window instead of to a whole recording. The key
failure modes are silent: a zero-phase filter may stop being zero-phase on short windows, and
spectral estimates can be biased if a window is tapered twice.

The repository contains the paper, the experiments, and the poster materials:

- [Paper](paper.tex) and [references](references.bib)
- [Experiment scripts and figures](experiments/)
- [Benchmark findings](experiments/FINDINGS.md)
- [Poster plan](Poster/README.md)

## What this work shows

- Overlap-add removes window seam artifacts with only a small latency cost.
- `filtfilt` has a real length floor, so short windows need a deterministic safety check.
- Causal fallback introduces measurable event-timing error when the zero-phase floor is not met.
- Tapering twice biases relative band-power estimates; taper once.
- The safe-window scheduler keeps the streaming path far below real time on synthetic and clinical
  EDF data.

## Experiment flow

```mermaid
flowchart LR
    Synthetic[Synthetic signals] --> Methods[Windowed DSP methods]
    Clinical[CHB-MIT and Sleep-EDF] --> Methods
    Methods --> Correctness[Seams, phase, timing, bandpower]
    Methods --> Runtime[Direct per-window latency]
    Correctness --> Findings[Versioned findings and figures]
    Runtime --> Findings
    Findings --> Manuscript[IEEE SPMB-format manuscript draft]
```

## Repository contents

- `paper.tex` - paper source.
- `references.bib` - bibliography.
- `experiments/` - NumPy/SciPy/MNE scripts for the DSP reference implementation, safe-window
  scheduler, EDF runtime benchmark, and figures.
- `Poster/` - poster-focused summary that isolates the strongest filtering result.

## Experiments at a glance

- `experiments/dsp.py` - reference FIR bandpass and notch filtering.
- `experiments/safe_window.py` - zero-phase length-floor guardrail.
- `experiments/windowing.py` - whole-signal, naive per-window, and overlap-add filtering.
- `experiments/synth.py` - synthetic ground truth signals.
- `experiments/benchmark_edf_lengths.py` - EDF-duration throughput benchmark.
- `experiments/benchmark_latency.py` - direct per-window latency benchmark.
- `experiments/exp_edge_policy.py` - true-boundary and interior edge policies.

## Data

The benchmark uses synthetic EEG plus two open clinical datasets for external validity:

- PhysioNet CHB-MIT EEG, 256 Hz
- Sleep-EDF Expanded, 100 Hz

The EDF files are downloaded at run time and are not committed to the repository.

## Reproducing the results

The findings are documented in [experiments/FINDINGS.md](experiments/FINDINGS.md). The exact
package versions are pinned in `experiments/requirements.txt`.

Typical entry points:

```bash
cd experiments
python3 run_boundary_experiment.py
python3 exp_filter_fidelity.py
python3 exp_regime.py
python3 exp_bandpower_equiv.py
python3 exp_multisubject.py
python3 exp_sleepedf.py
python3 benchmark_edf_lengths.py
python3 benchmark_latency.py
python3 exp_edge_policy.py
```

If `mne` fails to import because of `numba`, set `NUMBA_DISABLE_JIT=1` before running the
experiments.

## Status

The paper draft, benchmark scripts, and poster materials are all in place. The main results are
already summarized in `experiments/FINDINGS.md` and can be reused directly in the submission.

The measured worst-case p95 filter-plus-feature latency is 6.46 ms for 8-channel CHB-MIT and 1.63 ms for 2-channel Sleep-EDF, under the stated 16.7 ms refresh budget. These are direct per-window measurements for the checked-in benchmark methods, not concurrent ingestion or production-service latency claims.

The clinical EDF files are downloaded separately and are not redistributed. No open-source license has been selected; reuse rights remain reserved until the owner adds one.
