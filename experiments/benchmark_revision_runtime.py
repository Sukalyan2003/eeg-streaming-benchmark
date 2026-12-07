"""Repeated DSP request measurements and a measured loopback reference viewer.

This is a reference application, not NeuroAstra or a deployed cloud benchmark.
EDF access, DSP, features, JSON encoding, browser transfer/decoding and canvas
render-to-next-frame are measured explicitly. Network conditions are loopback.
"""
from __future__ import annotations
import os
for _key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]: os.environ[_key]="1"
os.environ.setdefault("MPLCONFIGDIR","/tmp/eeg-spmb-matplotlib")

import argparse
import json
import platform
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mne
import numpy as np
from scipy import signal
from revision_dsp import (bandpower, coefficients, notch_coefficients, strict_filter,
                          fir_overlap_add_zero_phase,stateful_causal)
from run_revision_experiments import OUT, write_csv


def manifest():return [r for r in json.loads((OUT/"data_manifest.json").read_text()) if r["included"]]


def load_window(row,start_s,channels=4,context=2):
    fs=row["fs"];p=max(round(context*fs),int(np.ceil((607-fs)/2)))
    raw=mne.io.read_raw_edf(row["path"],preload=False,verbose="ERROR",infer_types=False)
    a=round(start_s*fs);lo=max(0,a-p);hi=min(raw.n_times,a+round(fs)+p)
    x=raw.get_data(picks=row["picks"][:channels],start=lo,stop=hi)*1e6
    raw.close()
    return x,a-lo,round(fs)


def filter_features(x,row,offset,w):
    y=strict_filter(x,row["fs"],mains=row["mains"])[...,offset:offset+w]
    t=time.perf_counter_ns()
    features=np.stack([bandpower(ch,row["fs"]) for ch in y])
    return y,features,t


def requests():
    rows=[];summaries=[]
    rng=np.random.default_rng(20261003)
    for row in manifest():
        fs=row["fs"]
        # Same contiguous requests are repeated. Loading is explicitly outside DSP timing.
        start=min(10,max(0,(row["duration_s"]-8)/2))
        x,off,w=load_window(row,start,channels=4)
        for _ in range(5):filter_features(x,row,off,w)
        for rep in range(3):
            for request in range(30):
                t0=time.perf_counter_ns();y,features,t1=filter_features(x,row,off,w);t2=time.perf_counter_ns()
                rows.append(dict(dataset=row["dataset"],recording=row["recording"],subject=row["subject"],
                                 fs=fs,channels=len(x),repetition=rep,request=request,
                                 filter_ms=(t1-t0)/1e6,feature_ms=(t2-t1)/1e6,total_dsp_ms=(t2-t0)/1e6))
        values=np.array([r["total_dsp_ms"] for r in rows if r["recording"]==row["recording"] and r["dataset"]==row["dataset"]])
        summaries.append(dict(dataset=row["dataset"],recording=row["recording"],channels=len(x),fs=fs,
                              requests=len(values),median_ms=float(np.median(values)),p95_ms=float(np.quantile(values,.95)),
                              maximum_ms=float(values.max())))
        print("runtime",row["dataset"],row["recording"],flush=True)
    write_csv("runtime_requests.csv",rows);write_csv("runtime_by_recording.csv",summaries)
    sweep=[]
    for channels in [1,2,4,8,16]:
        for taps in [52,102,202,402]:
            fs=256;n=round(fs*(1+2*max(2,(3*taps+1-fs)/(2*fs))))
            x=rng.normal(size=(channels,n))
            for _ in range(5):strict_filter(x,fs,taps,mains=60)
            vals=[]
            for _ in range(50):
                t=time.perf_counter_ns();strict_filter(x,fs,taps,mains=60);vals.append((time.perf_counter_ns()-t)/1e6)
            sweep.append(dict(channels=channels,taps=taps,fs=fs,input_samples=n,repetitions=50,
                              median_ms=float(np.median(vals)),p95_ms=float(np.quantile(vals,.95)),maximum_ms=max(vals)))
    write_csv("runtime_scaling.csv",sweep)
    # Equivalent FIR-only paths; the causal path has separately labeled semantics.
    x=np.stack([np.sin(2*np.pi*(8+i)*np.arange(1280)/256) for i in range(4)])
    b=coefficients(256);framework=[]
    calls={"scipy_two_pass":lambda:strict_filter(x,256),
           "mne_explicit_coefficients":lambda:mne.filter.filter_data(x,256,.5,30,method="iir",
               iir_params=dict(b=b,a=np.array([1.]),padlen=606),phase="zero",pad="reflect_limited",verbose="ERROR"),
           "scipy_overlap_add_equivalent":lambda:np.stack([fir_overlap_add_zero_phase(ch,b) for ch in x]),
           "stateful_causal_single_pass":lambda:np.stack([stateful_causal(ch,b,256) for ch in x])}
    for method,call in calls.items():
        for _ in range(5):call()
        for i in range(100):
            t=time.perf_counter_ns();call();elapsed=(time.perf_counter_ns()-t)/1e6
            framework.append(dict(method=method,request=i,channels=4,fs=256,input_samples=1280,total_ms=elapsed,
                                  semantics="causal, one-pass magnitude" if "causal" in method else "two-pass zero-phase"))
    write_csv("runtime_framework_requests.csv",framework)
    (OUT/"runtime_methodology.json").write_text(json.dumps(dict(
        timer="perf_counter_ns",warmup_requests=5,repetitions=3,requests_per_repetition=30,
        timed_region="strict FIR+optional notch filtering, crop, allocation and 1 s Welch features",
        outside_timing="Python startup excluded throughout; EDF loading, transport and rendering measured separately in reference viewer",
        scaling_inputs="independent deterministic synthetic channels, not duplicated EEG channels",
        platform=platform.platform()),indent=2)+"\n")


HTML='''<!doctype html><meta charset="utf-8"><title>EEG reference timing</title>
<canvas id="trace" width="1200" height="500"></canvas>
<script>
async function requestWindow(start){
 const t0=performance.now();
 const response=await fetch('/api/window?start='+start,{cache:'no-store'});
 const tHeaders=performance.now(); const text=await response.text(); const tTransfer=performance.now();
 const data=JSON.parse(text); const tDecoded=performance.now();
 const ctx=document.getElementById('trace').getContext('2d');ctx.clearRect(0,0,1200,500);
 data.samples.forEach((ch,i)=>{ctx.beginPath(); ch.forEach((v,j)=>{
  const x=1200*j/(ch.length-1),y=65+i*110-v*.4;
  if(j===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();});
 const tDraw=performance.now();
 await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
 const tFrame=performance.now();
 return {...data.timing,client_total_ms:tFrame-t0,headers_ms:tHeaders-t0,
 transfer_ms:tTransfer-tHeaders,decode_ms:tDecoded-tTransfer,
 canvas_ms:tDraw-tDecoded,frame_wait_ms:tFrame-tDraw};
}
</script>'''


def serve(port):
    # Fixed, upstream-verified public recording, selected without using timing results.
    row=next(r for r in manifest() if r["dataset"]=="chbmit" and r["recording"]=="chb01_01.edf")
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            if self.path=="/":
                body=HTML.encode();self.send_response(200);self.send_header("Content-Type","text/html");self.end_headers();self.wfile.write(body);return
            from urllib.parse import urlparse,parse_qs
            if urlparse(self.path).path!="/api/window":self.send_error(404);return
            start=float(parse_qs(urlparse(self.path).query).get("start",[10])[0])
            t0=time.perf_counter_ns();x,off,w=load_window(row,start);tLoad=time.perf_counter_ns()
            y,features,tFilt=filter_features(x,row,off,w);tFeat=time.perf_counter_ns()
            timing=dict(edf_load_ms=(tLoad-t0)/1e6,filter_ms=(tFilt-tLoad)/1e6,feature_ms=(tFeat-tFilt)/1e6)
            tEncode=time.perf_counter_ns()
            encoded=json.dumps(dict(samples=y.tolist(),features=features.tolist())).encode()
            timing["json_ms"]=(time.perf_counter_ns()-tEncode)/1e6
            # Append the small timing object without encoding the signal array twice.
            body=encoded[:-1]+b', "timing": '+json.dumps(timing).encode()+b'}'
            self.send_response(200);self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
    print("reference viewer listening",port,flush=True)
    ThreadingHTTPServer(("127.0.0.1",port),Handler).serve_forever()


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--serve",type=int);args=parser.parse_args()
    if args.serve:serve(args.serve)
    else:requests()
