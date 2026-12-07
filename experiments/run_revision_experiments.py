"""Reviewer-driven evaluation with frozen sampling rules and traceable outputs.

Run after validate_revision_data.py. All signal units are microvolts. Runtime is
measured separately; no network/file loads are mislabeled as DSP execution.
"""
from __future__ import annotations

import os
for _thread_env in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_thread_env] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/eeg-spmb-matplotlib")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import argparse
import csv
import json
import platform
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import scipy
from scipy import signal, stats

from revision_dsp import (BANDS, bandpower, coefficients, context_filter,
                          delay_compensated, fir_overlap_add_zero_phase,
                          stateful_causal, strict_filter)

OUT = Path(__file__).resolve().parent / "results" / "revision"
PROTOCOL = {
    "seed": 20261003, "real_intervals_s": 120, "interval_centers": [0.1, 0.5, 0.9],
    "maximum_channels": 4, "real_window_s": 8,
    "real_contexts_s": [0.5, 1, 2, 4], "taps": 202,
    "context_sweep_rates": [100, 200, 256, 512], "context_sweep_taps": [52, 202, 402],
    "context_sweep_s": [0, 0.125, 0.25, 0.5, 1, 2, 4, 8],
    "synthetic_seeds": list(range(12)), "absolute_tolerance_uv": 0.1,
    "normalized_tolerance": 0.01, "bootstrap_samples": 10000,
    "inference": "average channels and intervals per recording, then recordings per subject; two-sided exact sign test and subject bootstrap",
    "selection": "all structurally valid, nonduplicate known-source local files; no outcome-based exclusion",
    "clinical_claim": "quantitative EEG feature fidelity only; no diagnostic benefit established",
    "revision_date": "2026-10-03",
}


def write_csv(name, rows):
    if not rows:
        raise ValueError(f"No results for {name}")
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def synthetic(fs, seed, duration=60):
    """Nonstationary continuous signal with bursts, a drift and amplitude transition."""
    rng = np.random.default_rng(seed)
    t = np.arange(round(fs * duration)) / fs
    envelope = 0.6 + 0.4 * np.sin(2 * np.pi * 0.08 * t) ** 2
    x = 18 * envelope * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2 * np.pi))
    x += 9 * np.sin(2 * np.pi * 2 * t + rng.uniform(0, 2 * np.pi))
    x += 4 * np.sin(2 * np.pi * 20 * t + rng.uniform(0, 2 * np.pi))
    x += 15 * np.exp(-((t - 30.3) / 0.04) ** 2)
    x += 8 * np.tanh((t - 30) / 0.03)
    x += rng.normal(0, 1, len(t))
    if fs > 100:
        x += 5 * np.sin(2 * np.pi * 50 * t)
    return x


def context_sweep():
    rows = []
    for fs in PROTOCOL["context_sweep_rates"]:
        for taps in PROTOCOL["context_sweep_taps"]:
            for seed in PROTOCOL["synthetic_seeds"]:
                x = synthetic(fs, seed)
                gt = strict_filter(x, fs, taps, 50)
                a, b = round(30 * fs), round(31 * fs)
                minimum_context=max(0,int(np.ceil((3*taps+1-fs)/2)))/fs
                # The derived library minimum is evaluated in addition to the fixed grid.
                for context in sorted(set(PROTOCOL["context_sweep_s"]+[minimum_context])):
                    p = round(context * fs)
                    valid = b - a + 2 * p > 3 * taps
                    error = normalized = None
                    if valid:
                        y = strict_filter(x[a - p:b + p], fs, taps, 50)[p:p + b - a]
                        error = rmse(y - gt[a:b])
                        normalized = error / max(rmse(gt[a:b]), 1e-12)
                    rows.append(dict(fs=fs, taps=taps, seed=seed, context_s=context,
                                     valid_call=valid, rmse_uv=error, normalized_rmse=normalized,
                                     passes_absolute=valid and error <= PROTOCOL["absolute_tolerance_uv"],
                                     passes_normalized=valid and normalized <= PROTOCOL["normalized_tolerance"]))
            print("context sweep", fs, taps, flush=True)
    write_csv("context_sweep.csv", rows)
    summary = []
    for fs in PROTOCOL["context_sweep_rates"]:
        for taps in PROTOCOL["context_sweep_taps"]:
            valid_min = max(0, int(np.ceil((3 * taps + 1 - fs) / 2))) / fs
            passed = []
            for context in sorted({r["context_s"] for r in rows if r["fs"]==fs and r["taps"]==taps}):
                sub = [r for r in rows if r["fs"] == fs and r["taps"] == taps and r["context_s"] == context]
                if all(r["passes_absolute"] and r["passes_normalized"] for r in sub):
                    passed.append(context)
            minimum_rows=[r for r in rows if r["fs"]==fs and r["taps"]==taps and r["context_s"]==valid_min]
            summary.append(dict(fs=fs, taps=taps, call_min_context_s=valid_min,
                                minimum_call_worst_rmse_uv=max(r["rmse_uv"] for r in minimum_rows),
                                smallest_tested_fidelity_context_s=min(passed) if passed else None))
    write_csv("context_requirements.csv", summary)
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7))
    for fs in PROTOCOL["context_sweep_rates"]:
        sub = [r for r in rows if r["fs"] == fs and r["taps"] == 202 and r["valid_call"]]
        cs = sorted({r["context_s"] for r in sub})
        axes[0].plot(cs, [max(r["rmse_uv"] for r in sub if r["context_s"] == c) for c in cs],
                     "o-", label=f"{fs} Hz")
    axes[0].axhline(0.1, color="k", ls="--", lw=0.8)
    axes[0].set(xlabel="Context each side (s)", ylabel="Worst RMSE across 12 seeds (µV)", yscale="log")
    axes[0].legend(fontsize=7)
    for taps in PROTOCOL["context_sweep_taps"]:
        sub = [r for r in summary if r["taps"] == taps]
        axes[1].plot([r["fs"] for r in sub], [r["call_min_context_s"] for r in sub], "--", label=f"{taps}: call")
        axes[1].plot([r["fs"] for r in sub], [r["smallest_tested_fidelity_context_s"] for r in sub], "o-", label=f"{taps}: fidelity")
    axes[1].set(xlabel="Sampling rate (Hz)", ylabel="Context each side (s)")
    axes[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_context_requirements.png", dpi=300)
    plt.close(fig)


def segment_for(row, fraction, seconds=120):
    """Lazy EDF access; pick actual channels, preserve native sampling and units."""
    raw = mne.io.read_raw_edf(row["path"], preload=False, verbose="ERROR", infer_types=False)
    fs = row["fs"]
    length = min(raw.n_times, round(seconds * fs))
    start = round(fraction * (raw.n_times - length))
    data = raw.get_data(picks=row["picks"][:PROTOCOL["maximum_channels"]], start=start, stop=start + length) * 1e6
    raw.close()
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite evaluation signal")
    return data, start / fs


def real_fidelity():
    manifest = json.loads((OUT / "data_manifest.json").read_text())
    rows, feature_rows, edge_rows = [], [], []
    for row in [r for r in manifest if r["included"]]:
        fs = row["fs"]
        fractions = [0.5] if row["duration_s"] < 360 else PROTOCOL["interval_centers"]
        for interval, fraction in enumerate(fractions):
            data, start_s = segment_for(row, fraction)
            w = round(PROTOCOL["real_window_s"] * fs)
            n = data.shape[1]
            seams = np.arange(w, n, w)
            # Avoid artificial analysis-interval edges and partial last windows.
            seams = seams[(seams >= 4 * fs) & (seams <= n - 4 * fs)]
            if not len(seams):
                continue
            mask = np.zeros(n, bool)
            for s in seams:
                mask[max(0, s - round(0.05 * fs)):s + round(0.05 * fs)] = True
            for channel, x in enumerate(data):
                gt = strict_filter(x, fs, mains=row["mains"])
                # 8 s windows exceed the 607-sample floor at every included rate.
                naive = context_filter(x, fs, 8, 0, mains=row["mains"])
                baseline = rmse((naive - gt)[mask])
                for context in PROTOCOL["real_contexts_s"]:
                    y = context_filter(x, fs, 8, context, mains=row["mains"])
                    error = rmse((y - gt)[mask])
                    common = dict(dataset=row["dataset"], subject=row["subject"], recording=row["recording"],
                                  upstream_hash_match=row["upstream_hash_match"], interval=interval,
                                  interval_start_s=start_s, channel=channel, fs=fs, context_s=context)
                    rows.append(dict(**common, naive_rmse_uv=baseline, context_rmse_uv=error,
                                     reduction_db=20 * np.log10(max(baseline, 1e-12) / max(error, 1e-12))))
                    # Quantitative EEG task: 2 s feature epochs straddling each seam.
                    differences = []
                    naive_differences = []
                    for seam in seams:
                        sl = slice(seam - round(fs), seam + round(fs))
                        ref = bandpower(gt[sl], fs)
                        differences.append(np.max(np.abs(bandpower(y[sl], fs) - ref)) * 100)
                        naive_differences.append(np.max(np.abs(bandpower(naive[sl], fs) - ref)) * 100)
                    feature_rows.append(dict(**common, naive_feature_max_pp=float(np.mean(naive_differences)),
                                             context_feature_max_pp=float(np.mean(differences))))
        # True recording boundaries: references include at least 60 s one-sided
        # data when available, never a mid-record slice relabeled as record start.
        for location, fraction in [("record_start", 0), ("record_end", 1)]:
            data, _ = segment_for(row, fraction, seconds=60)
            for channel, x in enumerate(data):
                gt = strict_filter(x, fs, mains=row["mains"])
                w = round(fs)
                for context in [0.5, 1, 2, 4, 8]:
                    nfetch = min(len(x), max(3 * 202 + 1, round((1 + context) * fs)))
                    arr = x[:nfetch] if location == "record_start" else x[-nfetch:]
                    y = strict_filter(arr, fs, mains=row["mains"])
                    a, b = (y[:w], gt[:w]) if location == "record_start" else (y[-w:], gt[-w:])
                    edge_rows.append(dict(dataset=row["dataset"], subject=row["subject"], recording=row["recording"],
                                          channel=channel, location=location, context_s=context,
                                          rmse_uv=rmse(a-b), feature_max_pp=float(np.max(np.abs(bandpower(a, fs)-bandpower(b, fs)))*100)))
        print("real fidelity", row["dataset"], row["recording"], flush=True)
        write_csv("real_fidelity.csv", rows)
        write_csv("real_features.csv", feature_rows)
        write_csv("record_edges.csv", edge_rows)
    summarize_real(rows, feature_rows)


def subject_values(rows, dataset, context, outcome):
    # Channels/intervals -> recording; recordings -> subject (equal weighting).
    recordings = defaultdict(list)
    for r in rows:
        if r["dataset"] == dataset and float(r["context_s"]) == context:
            recordings[(r["subject"], r["recording"])].append(float(r[outcome]))
    subjects = defaultdict(list)
    for (sub, rec), vals in recordings.items():
        subjects[sub].append(np.mean(vals))
    return {sub: float(np.mean(vals)) for sub, vals in subjects.items()}


def paired_summary(a, b):
    keys = sorted(set(a) & set(b))
    aa, bb = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
    delta = aa-bb
    nonzero = delta[delta != 0]
    p = stats.binomtest(int(np.sum(nonzero > 0)), len(nonzero), .5).pvalue if len(nonzero) else 1.
    rng = np.random.default_rng(PROTOCOL["seed"])
    boot = delta[rng.integers(0, len(keys), size=(10000, len(keys)))].mean(axis=1)
    ci = np.quantile(boot, [.025, .975])
    return dict(n_subjects=len(keys), naive_mean=float(aa.mean()), context_mean=float(bb.mean()),
                mean_paired_reduction=float(delta.mean()), ci95_low=float(ci[0]), ci95_high=float(ci[1]),
                exact_sign_p=float(p), improved_subjects=int(np.sum(delta > 0)))


def summarize_real(rows, features):
    summaries = []
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    fig, axes = plt.subplots(1, len(datasets), figsize=(2.2 * len(datasets), 2.6), squeeze=False)
    for i, ds in enumerate(datasets):
        for context in PROTOCOL["real_contexts_s"]:
            a = subject_values(rows, ds, context, "naive_rmse_uv")
            b = subject_values(rows, ds, context, "context_rmse_uv")
            f1 = subject_values(features, ds, context, "naive_feature_max_pp")
            f2 = subject_values(features, ds, context, "context_feature_max_pp")
            s = paired_summary(a, b)
            f = paired_summary(f1, f2)
            summaries.append(dict(dataset=ds, context_s=context, **s,
                                  feature_naive_pp=f["naive_mean"], feature_context_pp=f["context_mean"],
                                  feature_p=f["exact_sign_p"], feature_delta_ci_low=f["ci95_low"],
                                  feature_delta_ci_high=f["ci95_high"]))
            if context == 2:
                for key in a:
                    axes[0,i].plot([0, 1], [a[key], b[key]], "o-", color="tab:blue", alpha=.6, ms=3)
        axes[0,i].set(title=ds, xticks=[0,1], xticklabels=["Independent", "Context 2 s"], yscale="log")
        axes[0,i].tick_params(axis="x", labelsize=7)
    axes[0,0].set_ylabel("Subject mean seam RMSE (µV)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_subject_pairs.png", dpi=300)
    plt.close(fig)
    write_csv("real_subject_summary.csv", summaries)
    # These are exploratory comparisons. Correct across every tested dataset x
    # context, rather than claiming a primary contrast was preregistered.
    for pkey,newkey in [("exact_sign_p","seam_holm_p"),("feature_p","feature_holm_p")]:
        ordered=sorted(summaries,key=lambda r:r[pkey]);previous=0
        for i,r in enumerate(ordered):
            previous=max(previous,min(1,(len(ordered)-i)*r[pkey]));r[newkey]=previous
    write_csv("all_adjusted_subject_contrasts.csv",summaries)
    write_csv("two_second_subject_contrasts.csv",[r for r in summaries if r["context_s"]==2])
    # Matching published checksums defines an independently reported sensitivity
    # stratum; derived local prefixes are never represented as canonical releases.
    canonical_rows=[r for r in rows if r["upstream_hash_match"]]
    canonical_features=[r for r in features if r["upstream_hash_match"]]
    sensitivity=[]
    for ds in ["chbmit","sleepedf","hmc"]:
        a=subject_values(canonical_rows,ds,2,"naive_rmse_uv")
        b=subject_values(canonical_rows,ds,2,"context_rmse_uv")
        if a:sensitivity.append(dict(dataset=ds,**paired_summary(a,b)))
    write_csv("canonical_file_sensitivity.csv",sensitivity)


def integrate_relative(f, p):
    vals = []
    for lo, hi in BANDS.values():
        ff = np.r_[lo, f[(f > lo) & (f < hi)], hi]
        vals.append(np.trapezoid(np.interp(ff, f, p), ff))
    a = np.array(vals)
    return a / a.sum()


def spectral_truth():
    fs, duration, rows = 200, 10, []
    t = np.arange(fs * duration) / fs
    base_freq, base_amp = [2, 6, 10, 20], [10, 6, 16, 4]
    for case in ["interior_tones", "theta_boundary_7.9Hz", "alpha_boundary_8.1Hz"]:
        freqs, amps = list(base_freq), list(base_amp)
        if case != "interior_tones":
            freqs.append(7.9 if case.startswith("theta") else 8.1)
            amps.append(12)
        truth = np.zeros(4)
        for f, a in zip(freqs, amps):
            for i, (lo, hi) in enumerate(BANDS.values()):
                if lo <= f < hi:
                    truth[i] += a*a/2
        truth /= truth.sum()
        for seed in PROTOCOL["synthetic_seeds"]:
            rng = np.random.default_rng(seed)
            phases = rng.uniform(0, 2*np.pi, len(freqs))
            x = sum(a*np.sin(2*np.pi*f*t+phase) for f,a,phase in zip(freqs,amps,phases))
            for estimator in ["welch", "welch_pre_hann", "multitaper", "multitaper_pre_hann", "mne_welch_matched"]:
                xx = x*np.hanning(len(x)) if "pre_hann" in estimator else x
                if estimator.startswith("welch"):
                    f,p = signal.welch(xx, fs=fs, window="hann", nperseg=400, noverlap=200,
                                       nfft=400, detrend="constant", scaling="density", average="mean")
                elif estimator.startswith("multitaper"):
                    p,f = mne.time_frequency.psd_array_multitaper(xx, sfreq=fs, bandwidth=2,
                            adaptive=False, low_bias=True, normalization="full", remove_dc=True,
                            n_jobs=1, verbose="ERROR")
                else:
                    p,f = mne.time_frequency.psd_array_welch(xx, sfreq=fs, n_fft=400,
                            n_per_seg=400, n_overlap=200, window="hann", average="mean",
                            remove_dc=True, verbose="ERROR")
                estimate = integrate_relative(f,p)
                for i,band in enumerate(BANDS):
                    rows.append(dict(case=case, seed=seed, estimator=estimator, band=band,
                                     truth_pct=truth[i]*100, estimate_pct=estimate[i]*100,
                                     signed_bias_pp=(estimate[i]-truth[i])*100,
                                     abs_bias_pp=abs(estimate[i]-truth[i])*100))
    write_csv("spectral_ground_truth.csv", rows)
    summary=[]
    for case in sorted({r["case"] for r in rows}):
        for est in sorted({r["estimator"] for r in rows}):
            a=[r for r in rows if r["case"]==case and r["estimator"]==est]
            summary.append(dict(case=case,estimator=est,mean_abs_bias_pp=float(np.mean([r["abs_bias_pp"] for r in a])),
                                maximum_abs_bias_pp=max(r["abs_bias_pp"] for r in a)))
    write_csv("spectral_summary.csv",summary)
    fig,ax=plt.subplots(figsize=(6.5,2.5))
    estimators=["welch","welch_pre_hann","multitaper","multitaper_pre_hann"]
    cases=["interior_tones","theta_boundary_7.9Hz","alpha_boundary_8.1Hz"]
    for i,est in enumerate(estimators):
        y=[next(r["mean_abs_bias_pp"] for r in summary if r["case"]==case and r["estimator"]==est) for case in cases]
        ax.bar(np.arange(3)+(i-1.5)*.18,y,width=.18,label=est)
    ax.set(xticks=np.arange(3),xticklabels=["Interior tones","7.9 Hz tone","8.1 Hz tone"],ylabel="Mean absolute bias (pp)")
    ax.legend(fontsize=6,ncol=2);fig.tight_layout();fig.savefig(OUT/"fig_spectral_truth.png",dpi=300);plt.close(fig)
    print("spectral ground truth complete",flush=True)


def alternatives():
    rows=[]
    for fs in [100,200,256,512]:
        for taps in [52,202,402]:
            b=coefficients(fs,taps)
            for seed in range(12):
                x=synthetic(fs,seed); zp=strict_filter(x,fs,taps)
                causal=signal.lfilter(b,[1],x)
                state=stateful_causal(x,b,round(fs))
                oa=fir_overlap_add_zero_phase(x,b)
                framework=mne.filter.filter_data(x,fs,.5,30,method="iir",
                           iir_params=dict(b=b,a=np.array([1.]),padlen=3*taps),
                           phase="zero",pad="reflect_limited",verbose="ERROR")
                comp=delay_compensated(x,b,round(fs))
                # A single-pass zero-phase magnitude reference, independently evaluated
                # by centered FFT convolution. Interpolation error is measured explicitly.
                fractional_idx=np.arange(len(x))+(len(b)-1)/2
                full_convolution=signal.convolve(x,b,mode="full")
                ideal_single=np.interp(fractional_idx,np.arange(len(full_convolution)),full_convolution)
                margin=max(round(8*fs),2*taps)
                sl=slice(margin,-margin)
                rows.append(dict(fs=fs,taps=taps,seed=seed,
                                 state_vs_causal_max_uv=float(np.max(np.abs(state-causal))),
                                 oa_vs_two_pass_max_uv=float(np.max(np.abs(oa-zp))),
                                 mne_api_vs_two_pass_max_uv=float(np.max(np.abs(framework-zp))),
                                 compensated_vs_single_pass_rmse_uv=rmse((comp-ideal_single)[sl]),
                                 causal_vs_two_pass_rmse_uv=rmse((causal-zp)[sl]),
                                 compensated_vs_two_pass_rmse_uv=rmse((comp-zp)[sl]),
                                 group_delay_ms=1000*(taps-1)/2/fs))
    write_csv("alternative_policies.csv",rows)
    # Isolate notch transfer response without a bandpass obscuring the effect.
    notch=[]
    for fs in [200,256,512]:
        for mains in [50,60]:
            b,a=signal.iirnotch(mains,30 if mains==50 else 40,fs=fs)
            f=np.linspace(max(0,mains-5),mains+5,1001)
            _,h=signal.freqz(b,a,worN=f,fs=fs)
            db=20*np.log10(np.maximum(np.abs(h)**2,1e-6))
            for freq,gain in zip(f,db):notch.append(dict(fs=fs,mains=mains,frequency_hz=freq,gain_db=gain,floor_db=-120))
    write_csv("isolated_notch_response.csv",notch)
    print("alternative policies complete",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--phase",choices=["all","context","real","spectral","alternatives"],default="all")
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    protocol_path=OUT/"protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != PROTOCOL:
        raise ValueError("Protocol changed: explicitly archive old outputs before rerunning")
    protocol_path.write_text(json.dumps(PROTOCOL,indent=2)+"\n")
    env=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,mne=mne.__version__,
             platform=platform.platform(),thread_limits={k:os.environ[k] for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]})
    (OUT/"environment.json").write_text(json.dumps(env,indent=2)+"\n")
    phases={"context":context_sweep,"real":real_fidelity,"spectral":spectral_truth,"alternatives":alternatives}
    for phase,func in phases.items():
        if args.phase in ["all",phase]:
            t=time.perf_counter();func();print(phase,"elapsed s",round(time.perf_counter()-t,2),flush=True)


if __name__=="__main__":main()
