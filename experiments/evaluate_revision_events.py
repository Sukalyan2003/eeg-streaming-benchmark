"""Annotated seizure-onset and sleep-state quantitative EEG fidelity checks.

Annotations select signal conditions, not ground-truth filter outputs. We measure
fixed relative-band-power feature distortion, not diagnostic accuracy or clinician
interpretation. Technician annotations are never treated as exact spike peaks.
"""
import os
for _key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:os.environ[_key]="1"
os.environ.setdefault("MPLCONFIGDIR","/tmp/eeg-spmb-matplotlib")

import json
import re
from pathlib import Path
import mne
import numpy as np
from revision_dsp import strict_filter,bandpower
from run_revision_experiments import OUT,write_csv,rmse


def seizure_onsets(row):
    subject=row["recording"].split("_")[0]
    summary=OUT/"sources"/f"{subject}-summary.txt"
    if not summary.exists():return []
    sections=re.split(r"File Name:\s*",summary.read_text())
    for section in sections[1:]:
        if section.splitlines()[0].strip()==row["recording"]:
            return [(float(v),"seizure_onset") for v in re.findall(r"Seizure(?:\s+\d+)? Start Time:\s*(\d+) seconds",section)]
    return []


def sleep_epochs(row):
    if row["dataset"]!="sleepedf":return []
    folder=Path("/mnt/e/Avinya/EDF Files/physionet-sleep-eval")
    files=list(folder.glob(row["recording"][:6]+"*-Hypnogram.edf"))
    if len(files)!=1:return []
    annotations=mne.read_annotations(files[0])
    chosen=[]
    # Fixed maximum: first three complete 30 s epochs per scored sleep state.
    counts={};states={"Sleep stage W","Sleep stage 1","Sleep stage 2","Sleep stage 3","Sleep stage 4","Sleep stage R"}
    for onset,duration,description in zip(annotations.onset,annotations.duration,annotations.description):
        if description not in states:continue
        for j in range(min(3,int(duration//30))):
            center=float(onset+30*j+15)
            if 10 <= center <= row["duration_s"]-10 and counts.get(description,0)<3:
                chosen.append((center,description));counts[description]=counts.get(description,0)+1
    return chosen


def main():
    manifest=[r for r in json.loads((OUT/"data_manifest.json").read_text()) if r["included"]]
    rows=[]
    for row in manifest:
        events=seizure_onsets(row) if row["dataset"]=="chbmit" else sleep_epochs(row)
        if not events:continue
        raw=mne.io.read_raw_edf(row["path"],preload=False,verbose="ERROR",infer_types=False)
        fs=row["fs"]
        for event,(center,label) in enumerate(events):
            if center<10 or center>row["duration_s"]-10:continue
            # ±10 s interval is reference; feature epoch is ±1 s around onset/state center.
            start=round((center-10)*fs);stop=round((center+10)*fs)
            data=raw.get_data(picks=row["picks"][:4],start=start,stop=stop)*1e6
            a,b=round(9*fs),round(11*fs)
            for channel,x in enumerate(data):
                gt=strict_filter(x,fs,mains=row["mains"])[a:b]
                for context in [0,0.5,1,2,4]:
                    pad=round(context*fs);arr=x[a-pad:b+pad]
                    valid=len(arr)>606
                    if not valid:
                        rows.append(dict(dataset=row["dataset"],subject=row["subject"],recording=row["recording"],
                                         event=event,label=label,onset_s=center,channel=channel,context_s=context,
                                         valid_call=False,rmse_uv=None,feature_max_pp=None));continue
                    y=strict_filter(arr,fs,mains=row["mains"])[pad:pad+b-a]
                    rows.append(dict(dataset=row["dataset"],subject=row["subject"],recording=row["recording"],
                                     event=event,label=label,onset_s=center,channel=channel,context_s=context,
                                     valid_call=True,rmse_uv=rmse(y-gt),
                                     feature_max_pp=float(np.max(np.abs(bandpower(y,fs)-bandpower(gt,fs)))*100)))
        raw.close();print("annotated evaluation",row["dataset"],len(events),"events",flush=True)
    write_csv("annotated_feature_fidelity.csv",rows)
    summary={"recordings":len({r["recording"] for r in rows}),
             "annotated_events":{ds:len({(r["recording"],r["event"]) for r in rows if r["dataset"]==ds})
                                 for ds in ["chbmit","sleepedf"]},
             "meaning":"Fixed QEEG feature distortion at annotated signal conditions; no seizure detector or clinical benefit claim"}
    (OUT/"annotated_summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":main()
