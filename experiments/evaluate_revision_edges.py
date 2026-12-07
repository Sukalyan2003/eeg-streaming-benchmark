"""Locate recording-edge errors in time for explicit boundary policies."""
import os
for _key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:os.environ[_key]="1"
os.environ.setdefault("MPLCONFIGDIR","/tmp/eeg-spmb-matplotlib")
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_revision_experiments import OUT,segment_for,write_csv,rmse
from revision_dsp import strict_filter


def policies(x,fs,mains,location):
    w=round(4*fs)
    nf=min(len(x),round(12*fs));real=x[:nf] if location=="record_start" else x[-nf:]
    # Hold the available interior context identical. Reflection is used only
    # outside the true record edge, not at the retained display region's other end.
    pad=round(4*fs)
    extension=(pad,0) if location=="record_start" else (0,pad)
    reflected=strict_filter(np.pad(real,extension,mode="reflect"),fs,mains=mains)
    reflect_four=reflected[pad:pad+w] if location=="record_start" else reflected[nf-w:nf]
    corrected=strict_filter(real,fs,mains=mains)
    corrected=corrected[:w] if location=="record_start" else corrected[-w:]
    return reflect_four,corrected


def main():
    import sys
    if "--plot-only" in sys.argv:
        import csv
        with (OUT/"edge_error_profiles.csv").open() as f:rows=list(csv.DictReader(f))
        for r in rows:r["distance_s"]=float(r["distance_s"]);r["rmse_uv"]=float(r["rmse_uv"])
        plot_profiles(rows)
        return
    rows=[]
    manifest=[r for r in json.loads((OUT/"data_manifest.json").read_text()) if r["included"]]
    for row in manifest:
        if row["duration_s"]<16:continue
        fs=row["fs"]
        for location,fraction in [("record_start",0),("record_end",1)]:
            data,_=segment_for(row,fraction,seconds=60)
            for ci,x in enumerate(data):
                gt=strict_filter(x,fs,mains=row["mains"])
                target=gt[:round(4*fs)] if location=="record_start" else gt[-round(4*fs):]
                reflection,real=policies(x,fs,row["mains"],location)
                for policy,y in [("even_reflection",reflection),("real_one_sided_context",real)]:
                    error=y-target
                    if location=="record_end":error=error[::-1]
                    for j in range(16):
                        a,b=round(j*.25*fs),round((j+1)*.25*fs)
                        rows.append(dict(dataset=row["dataset"],subject=row["subject"],recording=row["recording"],
                                         channel=ci,location=location,policy=policy,distance_s=(j+.5)*.25,
                                         rmse_uv=rmse(error[a:b])))
        print("edge profile",row["dataset"],row["recording"],flush=True)
    write_csv("edge_error_profiles.csv",rows)
    (OUT/"edge_profile_methodology.json").write_text(json.dumps(dict(
        retained_s=4,available_real_context_s=12,reflection_s=4,
        reflection_location="outside actual record edge only; identical real interior context in both policies",
        reference_s=60,reference_short_records="all available samples",
        distance_bin_s=.25),indent=2)+"\n")
    plot_profiles(rows)


def plot_profiles(rows):
    fig,axes=plt.subplots(1,2,figsize=(6.5,2.6))
    for ax,location in zip(axes,["record_start","record_end"]):
        for policy in ["even_reflection","real_one_sided_context"]:
            sub=[r for r in rows if r["dataset"]=="chbmit" and r["location"]==location and r["policy"]==policy]
            ds=sorted({r["distance_s"] for r in sub})
            ax.plot(ds,[max(1e-10,np.median([r["rmse_uv"] for r in sub if r["distance_s"]==d])) for d in ds],"o-",ms=3,label=policy)
        ax.set(title=location,xlabel="Distance from record boundary (s)",yscale="log")
        ax.legend(fontsize=6)
    axes[0].set_ylabel("Median channel/record RMSE (µV)")
    fig.text(.5,.01,"Values < 1e−10 µV shown at display floor",ha="center",fontsize=7)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(OUT/"fig_record_edge_decay.png",dpi=300);plt.close(fig)


if __name__=="__main__":main()
