"""Generate the current findings summary from executed outputs."""
import csv
import json
from pathlib import Path
OUT=Path(__file__).resolve().parent/'results/revision'
LABELS={'chbmit':'CHB-MIT','sleepedf':'Sleep-EDF','hmc':'HMC','cap':'CAP','bdsp':'BDSP'}
def read(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def main():
    manifest=json.loads((OUT/'data_manifest.json').read_text())
    summary=json.loads((OUT/'data_validation_summary.json').read_text())
    lines=['# What the benchmark measured','',
      'The study evaluates windowed EEG filtering, band-power fidelity and request cost.',
      'The numbers below come from `results/revision/`. Outputs elsewhere are historical',
      'measurements of an older configuration. SciPy raises for short inputs; switching',
      'to causal filtering is an application policy.','',
      '## Validated sample','',
      '63 candidates: 53 included, 10 excluded. Repeated records are averaged within subject.','',
      '| Dataset | Recordings | Subjects | Hz | Complete-release hash matches |',
      '|---|---:|---:|---:|---:|']
    for ds,label in LABELS.items():
        a=[r for r in manifest if r['included'] and r['dataset']==ds]
        lines.append(f'| {label} | {len(a)} | {summary["subjects"][ds]} | {int(a[0]["fs"])} | {sum(r["upstream_hash_match"] for r in a)} |')
    lines += ['', 'All original 18 files match published hashes. Three invalid BDSP entries,',
      'four payload-inconsistent sleep files and three duplicate files/prefixes are excluded.',
      'Local sleep prefixes and supplied BDSP excerpts have explicit provenance limits.',
      'Unrelated EDFs were not used. The 46 groups are dataset-specific subjects, not a',
      'representative pooled clinical cohort.','',
      '## A valid call can miss the error target','',
      'For 202 coefficients, configured SciPy padding is 606 and minimum valid input 607.',
      'At 512 Hz, 0.09375 s per-side context permits the call but gives 0.199 µV worst RMSE;',
      '0.25 s is the smallest tested context passing both 0.1 µV and 1% normalized RMSE.',
      'At 200 Hz with 52 coefficients, the valid zero-context call gives 0.997 µV worst',
      'error, while 0.125 s passes. Targets are engineering choices, not clinical thresholds.',
      'See `context_requirements.csv` for all rate/coefficient configurations.','',
      '## Paired subject results: two-second context example','',
      '8 s windows; ±50 ms seam error; 2 s seam-centered features. Channels/intervals are',
      'averaged within record, then records within subject. All 20 context/dataset contrasts',
      'are exploratory, Holm-adjusted within each outcome family.','',
      '| Dataset | Naive seam RMSE (µV) | Reduction 95% CI (µV) | Holm p | Naive feature error (pp) |',
      '|---|---:|---:|---:|---:|']
    contrasts=read('two_second_subject_contrasts.csv')
    for ds,label in LABELS.items():
        r=next(r for r in contrasts if r['dataset']==ds)
        lines.append(f'| {label} | {float(r["naive_mean"]):.2f} | [{float(r["ci95_low"]):.2f}, {float(r["ci95_high"]):.2f}] | {float(r["seam_holm_p"]):.5f} | {float(r["feature_naive_pp"]):.2f} |')
    lines += ['', 'All five context-residual dataset means are below 0.001 µV and 0.001 pp.',
      'Sleep-EDF does not cross 0.05 after adjustment; CAP has two subjects and is descriptive.',
      'Complete-release sensitivity preserves large absolute reductions and their direction,',
      'not universal significance. Annotated checks cover four seizure onsets and 90 scored',
      'sleep epochs; they assess QEEG feature agreement, not detector accuracy. True-record',
      'edge profiles use 250 ms bins. A convention-based reference cannot establish unknown',
      'physiological continuation outside the file.','',
      '## Alternatives and independent spectral truth','',
      'Stateful causal blocks match one-pass filtering; equivalent FIR overlap-add matches',
      'two-pass zero phase. MNE’s matched API agrees exactly but shares SciPy primitives.',
      'Delay compensation retains one-pass magnitude and requires timestamp/lookahead',
      'semantics. BCILAB/commercial systems were not executed.','',
      'Welch/multitaper are compared with analytical A²/2 powers. Near-boundary tones yield',
      'maximum per-band errors about 10.5/11.9 pp. Extra Hann weighting is not uniformly',
      'detrimental. Exact estimator controls, nineteen retained DPSS tapers and band-endpoint',
      'integration are documented. The isolated notch’s −120 dB clipping floor is not precision.','',
      '## Repeated warm DSP requests','',
      '| Dataset | Median of recording medians (ms) | Worst recording p95 (ms) | Maximum (ms) |',
      '|---|---:|---:|---:|']
    for r in json.loads((OUT/'runtime_dataset_summary.json').read_text()):
        lines.append(f'| {LABELS[r["dataset"]]} | {r["median_ms"]:.2f} | {r["worst_p95_ms"]:.2f} | {r["maximum_ms"]:.2f} |')
    viewer=json.loads((OUT/'reference_viewer_summary.json').read_text())['metrics']
    lines += ['', 'DSP: 4,770 requests, five warm-ups per record, three repetitions of thirty calls,',
      'up to four actual channels, allocation included, EDF access excluded. Scaling times',
      'filtering alone on independent synthetic channels; framework timings are FIR-only.','',
      f'Local browser path: {viewer["client_total_ms"]["median"]:.1f} ms median, {viewer["client_total_ms"]["p95"]:.1f} ms p95,',
      f'{viewer["client_total_ms"]["max"]:.1f} ms maximum. EDF access median {viewer["edf_load_ms"]["median"]:.1f} ms;',
      f'filtering median {viewer["filter_ms"]["median"]:.2f} ms. Sixty requests follow five warm-ups.',
      'Two headless Chromium animation-frame callbacks are a frame-progress proxy, not',
      'physical display latency. Warm caches, loopback, one CPU and sequential requests',
      'limit generalization. Production-cloud performance and diagnostic benefit are untested.','',
      'See `REPRODUCING_REVISION.md` and `../submission/VERIFICATION.md` for reproducibility',
      'and the reviewer response for evidence. Author and conference actions are listed',
      'in `../submission/MANUAL_STEPS.md`.','']
    (OUT.parents[1]/'FINDINGS.md').write_text('\n'.join(lines))
    print('Updated findings from executed results.')
if __name__=='__main__':main()
