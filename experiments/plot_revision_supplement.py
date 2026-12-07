"""Additional reviewer-requested timing and boundary visuals; no new timing run."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/eeg-spmb-matplotlib")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.signal.windows import dpss
from revision_dsp import coefficients, strict_filter, stateful_causal, delay_compensated
from dsp import apply_bandpass

OUT = Path(__file__).resolve().parent / "results" / "revision"
LABELS = {"chbmit":"CHB-MIT", "sleepedf":"Sleep-EDF", "hmc":"HMC", "cap":"CAP", "bdsp":"BDSP"}

def read(name):
    with (OUT/name).open() as f: return list(csv.DictReader(f))

def main():
    rows = read("runtime_requests.csv")
    scaling = read("runtime_scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ds, label in LABELS.items():
        v = np.sort([float(r["total_dsp_ms"]) for r in rows if r["dataset"] == ds])
        axes[0].plot(v, np.arange(1, len(v)+1)/len(v), label=label)
    axes[0].set(xlabel="Filter + feature request (ms)", ylabel="Empirical cumulative fraction", xlim=(0, 8))
    axes[0].legend(fontsize=7)
    for taps in [52, 102, 202, 402]:
        a = [r for r in scaling if int(r["taps"]) == taps]
        axes[1].plot([int(r["channels"]) for r in a], [float(r["median_ms"]) for r in a], "o-", label=f"{taps} coefficients")
    axes[1].set(xlabel="Independent synthetic channels", ylabel="Median DSP request (ms)")
    axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT/"fig_runtime_distribution.png", dpi=300); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.2))
    ax = axes[0]
    ax.plot([0, 10], [1, 1], color="black", lw=3)
    ax.plot([0, 0], [.75, 1.25], color="black"); ax.plot([10, 10], [.75, 1.25], color="black")
    ax.axvspan(3, 7, alpha=.2, color="#14777b"); ax.axvspan(2, 3, alpha=.2, color="#c58b32"); ax.axvspan(7, 8, alpha=.2, color="#c58b32")
    ax.text(5, 1.45, "Display interval / viewport", ha="center", fontsize=9)
    ax.text(5, .45, "Internal viewport edges: fetch real samples on both sides", ha="center", fontsize=9)
    ax.text(0, 1.45, "Record start", ha="left", fontsize=9); ax.text(10, 1.45, "Record end", ha="right", fontsize=9)
    ax.set(xlim=(-.2,10.2), ylim=(.1,1.9)); ax.axis("off")
    ax = axes[1]
    boxes=[("Request",0,.9),("EDF read",1.2,1.1),("Filter + crop",2.6,1.3),("Features",4.2,1.0),("JSON / HTTP",5.5,1.3),("Decode / canvas",7.1,1.5),("2 frame callbacks",8.9,1.8)]
    for text, x, width in boxes:
        ax.add_patch(plt.Rectangle((x,.6),width,.6,facecolor="#edf3f6",edgecolor="#34566a"))
        ax.text(x+width/2,.9,text,ha="center",va="center",fontsize=7)
    ax.annotate("",xy=(5.2,.3),xytext=(2.6,.3),arrowprops=dict(arrowstyle="<->", color="#14777b"))
    ax.text(3.9,.08,"DSP timing",ha="center",fontsize=8)
    ax.text(5.3,1.5,"Client request-to-frame proxy covers the full reference path",ha="center",fontsize=9)
    ax.set(xlim=(-.1,10.9),ylim=(-.1,1.9)); ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT/"fig_boundaries_and_timing.png",dpi=300); plt.close(fig)

    # Isolated Gaussian timing marker: analytical delay, sampled peak and valid-call policy.
    # Broad 100-ms marker keeps the FIR peak measurable at all tested rates.
    events=[]
    fig, ax=plt.subplots(figsize=(6.8,2.4))
    for fs in [100,200,256,512]:
        t=np.arange(8*fs)/fs
        x=40*np.exp(-.5*((t-3)/.1)**2)
        b=coefficients(fs)
        causal=stateful_causal(x,b,round(fs)); aligned=delay_compensated(x,b,round(fs)); zero=strict_filter(x,fs)
        peak=lambda y: (np.nanargmax(y)/fs-3)*1000
        lo=round(2.8*fs); hi=lo+round(fs)
        legacy=apply_bandpass(x[lo:hi],fs,.5,30)
        events.append(dict(fs=fs,taps=202,marker_sigma_ms=100,analytic_delay_ms=201/(2*fs)*1000,
            causal_peak_shift_ms=peak(causal),compensated_peak_shift_ms=peak(aligned),zero_phase_peak_shift_ms=peak(zero),
            one_second_strict_valid=(fs>606),legacy_policy="causal fallback" if fs<=606 else "zero phase",
            legacy_peak_shift_ms=(lo/fs+np.argmax(legacy)/fs-3)*1000))
        if fs==200:
            ax.plot(t,x/40,label="Input marker",color="gray",ls="--")
            ax.plot(t,zero/max(zero),label="Two-pass zero phase")
            ax.plot(t,causal/max(causal),label="Stateful causal")
            ax.plot(t,aligned/np.nanmax(aligned),label="Delay compensated")
    ax.set(xlim=(2.5,4),xlabel="Time (s)",ylabel="Peak-normalized amplitude")
    ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(OUT/"fig_timing_marker.png",dpi=300); plt.close(fig)
    with (OUT/"timing_marker.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(events[0])); w.writeheader(); w.writerows(events)
    _, eigenvalues=dpss(2000,10,Kmax=20,return_ratios=True)
    (OUT/"spectral_taper_details.json").write_text(json.dumps(dict(n_samples=2000,fs=200,bandwidth_hz=2,
        time_half_bandwidth=10,candidate_tapers=20,low_bias_eigenvalue_threshold=.9,retained_tapers=int(np.sum(eigenvalues>.9))),indent=2)+"\n")
    print("Generated latency CDF/scaling, boundary/timing schematic, sampled marker results and taper details.")

if __name__ == "__main__": main()
