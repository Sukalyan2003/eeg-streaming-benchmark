# Reproducing the benchmark

Run from the repository root. The executed environment used Python 3.12.3 and the
exact pins in `experiments/requirements.txt`; see `results/revision/environment.json`.
Document dependencies are separately pinned in `submission/requirements.txt`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r experiments/requirements.txt -r submission/requirements.txt
```

## Data prerequisites

The original 18 public EDFs are in `experiments/data/` (not redistributed). Additional
known-source sleep files and hypnograms are in
`/mnt/e/Avinya/EDF Files/physionet-sleep-eval`, and `bdsp_20.tar.gz` is under
`/mnt/e/Avinya/EDF Files`. The validator's `EXTERNAL` constant and the annotated
evaluation's hypnogram path record this execution layout; adapt these paths explicitly
for another machine. BDSP requires eligible credentialed access. Do not substitute
unrelated EDFs with uncertain provenance.

`fetch_revision_data.py` downloads the fixed additional CHB-MIT selection from the
official PhysioNet public S3 mirror and verifies published SHA256 values. Canonical
checksum manifests and seizure summaries are retained in `results/revision/sources/`.
Validation produces the definitive included/excluded manifest before experiments.
Long public files have start/middle/end signal checks; BDSP excerpts have full-duration
reads of up to eight selected EEG channels. Header calibration/rates are checked across
recognized EEG channels; the experiment uses up to four. Validation is bounded signal
and file consistency checking, not authentication of a locally shortened file's entire
download history.

```bash
.venv/bin/python experiments/fetch_revision_data.py
.venv/bin/python experiments/validate_revision_data.py
.venv/bin/python experiments/run_revision_experiments.py --phase all
.venv/bin/python experiments/evaluate_revision_events.py
.venv/bin/python experiments/evaluate_revision_edges.py
```

The protocol includes fixed seed, intervals, contexts, coefficient counts and tolerances.
Exact derived call-minimum contexts augment the fixed synthetic grid. Statistical
comparisons are exploratory, with Holm correction across 20 dataset/context contrasts
per outcome family; the two-second example was not preregistered as primary. The
protocol JSON is checked against the script before reruns to prevent silently mixing
incompatible configurations. Archive old outputs explicitly before intentional changes.

## Timing: run in isolation

Do not run scientific analyses, PDF rendering or tests concurrently with timing.
BLAS/OpenMP thread limits are set before scientific imports. Timing is nondeterministic;
different machines and OS loads will give different results. Preserve original timing
outputs when comparing later runs.

```bash
.venv/bin/python experiments/benchmark_revision_runtime.py
```

In one terminal start the local server; in another run the browser benchmark using a
compatible existing Playwright installation and Chromium executable. The executed
browser version is recorded in `reference_viewer_summary.json`. Stop the server after
the browser run. It binds to loopback only.

```bash
.venv/bin/python experiments/benchmark_revision_runtime.py --serve 8766
EEG_PLAYWRIGHT_PATH=/absolute/path/to/playwright \
EEG_CHROMIUM_PATH=/absolute/path/to/chromium \
node experiments/benchmark_reference_viewer.cjs
```

The script defaults record the local tools used here, not a portable dependency
installation. DSP requests use 53×90=4,770 samples. The scaling arm times filtering
alone (50 repetitions/case); framework API timings are FIR-only (100 calls/method).
The reference viewer uses 60 requests after five warm-ups. A client timer includes
two animation-frame callbacks, which are a frame-progress proxy, not physical paint.

```bash
.venv/bin/python experiments/plot_revision_supplement.py
.venv/bin/python experiments/export_revision_results.py
.venv/bin/python experiments/write_revision_findings.py
.venv/bin/python experiments/plot_publication_figures.py
MPLCONFIGDIR=/tmp/eeg-spmb-matplotlib .venv/bin/python -m unittest discover -s tests -v
```

## Documents

For a figure-only edit, run `plot_publication_figures.py` on the saved results. It reads
the CSVs and produces six vector PDFs plus poster PNGs at their final printed sizes.
It does not rerun measurements. Run it after any older plotting scripts, which create
the earlier PNG layouts.

`export_revision_results.py` generates manuscript numbers/tables directly from CSV/JSON.
Build the full paper in `submission/build/`. Repeat the final LaTeX pass if labels or
citations change.

```bash
mkdir -p submission/build
pdflatex -interaction=nonstopmode -halt-on-error -jobname=revised_paper -output-directory=submission/build paper.tex
bibtex submission/build/revised_paper
pdflatex -interaction=nonstopmode -halt-on-error -jobname=revised_paper -output-directory=submission/build paper.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=revised_paper -output-directory=submission/build paper.tex
```

The repository includes the built [manuscript](../submission/revised_paper.pdf)
and [publication PDFs](../submission/README.md). The poster builder reads the saved
measurements and produces the 40 × 30 inch vector poster.

```bash
.venv/bin/python Poster/build_poster.py
.venv/bin/python submission/build_final_submission.py
```
