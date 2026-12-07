"""Validate known-source EDFs and safe BDSP archive members before evaluation.

No unrelated patient files are scanned. Patient/recording header text and annotation
free text are not emitted. Raw archive extracts live in ignored revision_data/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tarfile
import urllib.request
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "revision"
DATA = ROOT / "revision_data"
EXTERNAL = Path("/mnt/e/Avinya/EDF Files")
SOURCES = {
    "chbmit": "https://physionet.org/files/chbmit/1.0.0/",
    "sleepedf": "https://physionet.org/files/sleep-edfx/1.0.0/",
    "hmc": "https://physionet.org/files/hmc-sleep-staging/1.1/",
    "cap": "https://physionet.org/files/capslpdb/1.0.0/",
    "bdsp": "https://doi.org/10.60508/v99k-ek82",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def header(path):
    """Check exact EDF payload size, physical calibration and all record counts."""
    with Path(path).open("rb") as f:
        h = f.read(256)
        if len(h) != 256 or h[:8].strip() != b"0":
            raise ValueError("Not an EDF header")
        hb, nr = int(h[184:192]), int(h[236:244])
        dr, ns = float(h[244:252]), int(h[252:256])
        if ns <= 0 or nr <= 0 or dr <= 0 or hb != 256 * (ns + 1):
            raise ValueError("Invalid/empty EDF record dimensions")
        ch = f.read(hb - 256)
    labels = [ch[i * 16:(i + 1) * 16].decode("ascii").strip() for i in range(ns)]
    def field(offset, width):
        return [ch[offset * ns + i * width:offset * ns + (i + 1) * width]
                .decode("ascii").strip() for i in range(ns)]
    units = field(96, 8)
    pmin = np.array(field(104, 8), float)
    pmax = np.array(field(112, 8), float)
    dmin = np.array(field(120, 8), int)
    dmax = np.array(field(128, 8), int)
    samples = np.array(field(216, 8), int)
    if len(ch) != hb - 256 or np.any(samples <= 0):
        raise ValueError("Truncated/invalid channel header")
    # A negative physical slope can encode a reversed electrode polarity. Equal
    # limits are invalid; a negative slope is recorded, not silently inverted.
    invalid_calibration=(pmax==pmin)|(dmax<=dmin)
    # CHB-MIT explicitly includes dummy '-' channels; their digital limits may
    # both be zero. They are never selected as EEG or used to assess fidelity.
    if any(invalid_calibration[i] and labels[i] not in ["-","EDF Annotations"] for i in range(ns)):
        raise ValueError("Invalid physical/digital calibration")
    expected = hb + nr * int(samples.sum()) * 2
    if Path(path).stat().st_size != expected:
        raise ValueError("EDF payload size differs from declared record dimensions")
    return {"header_bytes": hb, "n_records": nr, "record_duration_s": dr,
            "duration_s": nr * dr, "labels": labels, "units": units,
            "rates": (samples / dr).tolist(), "negative_physical_slope_channels":
            [labels[i] for i in np.flatnonzero(pmax < pmin)],
            "ignored_dummy_calibration_channels":int(np.sum(invalid_calibration)),
            "reserved": h[192:236].decode("ascii").strip()}


def eeg_picks(labels, dataset, side_channels=None):
    if side_channels is not None:
        allowed = {r["name"] for r in side_channels if r.get("type") == "EEG"
                   and r.get("status", "good") == "good"}
        # Select recognized scalp electrodes; AUX3 is not a scalp EEG derivation.
        return [i for i, l in enumerate(labels) if normalize_label(l) in allowed and
                re.fullmatch(r"(Fp|AF|F|FC|C|CP|P|PO|O|T)[0-9z]+", normalize_label(l), re.I)]
    if dataset == "chbmit":
        return [i for i, l in enumerate(labels) if "-" in l and
                not any(k in l.upper() for k in ["ECG", "EKG", "VNS", "--"])
                and l != "-"]
    if dataset == "sleepedf":
        return [i for i, l in enumerate(labels) if l in ["EEG Fpz-Cz", "EEG Pz-Oz"]]
    return [i for i, l in enumerate(labels) if re.search(r"\b(F[34]|C[34]|O[12])\s*-\s*[AM][12]\b", l)
            or (dataset == "cap" and l.upper().startswith("EEG"))]


def normalize_label(label):
    """BIDS sidecars omit the optional EDF 'EEG ' prefix; retain electrode identity."""
    return re.sub(r"^EEG\s+", "", label.strip())


def official_checksums(dataset):
    target = OUT / "sources" / f"{dataset}_SHA256SUMS.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with urllib.request.urlopen(SOURCES[dataset] + "SHA256SUMS.txt", timeout=45) as r:
            target.write_bytes(r.read())
    result = {}
    for line in target.read_text().splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and len(parts[0]) == 64:
            result[Path(parts[1].strip().lstrip("*")).name] = parts[0]
    return result


def inventory():
    items = []
    for p in sorted((ROOT / "data").glob("*.edf")):
        ds = "chbmit" if p.name.startswith("chb") else "sleepedf"
        subject = p.name.split("_")[0] if ds == "chbmit" else p.name[:5]
        items.append((p, ds, subject, None, None, "original_local"))
    for p in sorted((DATA / "chbmit").glob("*.edf")):
        items.append((p, "chbmit", p.name.split("_")[0], None, None, "revision_public_download"))
    for p in sorted((EXTERNAL / "physionet-sleep-eval").glob("*.edf")):
        if p.name.startswith("SC") and p.name.endswith("-PSG.edf"):
            ds, subject = "sleepedf", p.name[:5]
        elif p.name.startswith("SN") and "sleepscoring" not in p.name.lower():
            ds, subject = "hmc", p.name[:5]
        elif p.name in ["n3.edf", "n11.edf"]:
            ds, subject = "cap", p.stem
        else:
            continue
        items.append((p, ds, subject, None, None, "user_supplied_sleep"))
    archive = EXTERNAL / "bdsp_20.tar.gz"
    archive_hash = sha256(archive)
    with tarfile.open(archive, "r:gz") as tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        for name in sorted(n for n in members if n.endswith("_eeg.edf")):
            # Do not extract archive paths, symlinks, or arbitrary member contents.
            stem = name[:-len("_eeg.edf")]
            key = hashlib.sha256(name.encode()).hexdigest()[:16]
            subject_match = re.search(r"sub-([^/]+)/", name)
            if subject_match is None:
                raise ValueError("BDSP member lacks subject grouping")
            subject = "bdsp_" + hashlib.sha256(subject_match[1].encode()).hexdigest()[:12]
            dest = DATA / "bdsp" / f"{key}.edf"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with dest.open("wb") as f:
                    f.write(tar.extractfile(members[name]).read())
            side = json.load(tar.extractfile(members[stem + "_eeg.json"]))
            channels = list(csv.DictReader(tar.extractfile(members[stem + "_channels.tsv"])
                                           .read().decode().splitlines(), delimiter="\t"))
            items.append((dest, "bdsp", subject, side, channels, "user_supplied_bdsp_archive"))
    return items, archive_hash


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    candidates, archive_hash = inventory()
    checks = {ds: official_checksums(ds) for ds in ["chbmit", "sleepedf", "hmc", "cap"]}
    rows, seen, seen_recordings = [], set(), set()
    for p, ds, subject, side, channels, provenance in candidates:
        row = {"recording": p.name, "dataset": ds, "subject": subject,
               "path": str(p), "source": SOURCES[ds], "provenance": provenance,
               "sha256": sha256(p), "bytes": p.stat().st_size,
               "included": False, "exclusion": "", "upstream_hash_match": False}
        try:
            meta = header(p)
            picks = eeg_picks(meta["labels"], ds, channels)
            if not picks:
                raise ValueError("No recognized scalp EEG channels")
            rates = [meta["rates"][i] for i in picks]
            if len(set(rates)) != 1 or rates[0] <= 60:
                raise ValueError("Mixed or unsupported EEG sampling rates")
            if any(meta["units"][i] not in ["uV", "µV", "mV", "V"] for i in picks):
                raise ValueError("Unrecognized EEG physical unit")
            if side:
                if side["SamplingFrequency"] != rates[0]:
                    raise ValueError("Sidecar sampling rate mismatch")
                if abs(side["RecordingDuration"] - meta["duration_s"]) > 1 / rates[0]:
                    raise ValueError("Sidecar duration mismatch")
                if len(channels) != len(meta["labels"]) - sum("Annotations" in l for l in meta["labels"]):
                    raise ValueError("Sidecar channel count mismatch")
                if not set(r["name"] for r in channels).issubset({normalize_label(l) for l in meta["labels"]}):
                    raise ValueError("Sidecar channel labels mismatch")
            if meta["duration_s"] < 8:
                raise ValueError("Less than 8 seconds of usable recording")
            raw = mne.io.read_raw_edf(p, preload=False, verbose="ERROR", infer_types=False)
            checked = []
            for fraction in ([0] if ds=="bdsp" else [0, 0.5, 1]):
                n = raw.n_times if ds=="bdsp" else min(raw.n_times, round(8 * raw.info["sfreq"]))
                start = round(fraction * (raw.n_times - n))
                a = raw.get_data(picks=picks[:8], start=start, stop=start + n) * 1e6
                if not np.isfinite(a).all():
                    raise ValueError("Nonfinite signal values")
                checked.append(float(np.min(np.std(a, axis=1))))
            raw.close()
            if max(checked) < 1e-6:
                raise ValueError("All inspected signal segments are flat")
            row.update(duration_s=meta["duration_s"], fs=rates[0],
                       eeg_channels=len(picks), picks=picks, labels=[meta["labels"][i] for i in picks],
                       negative_physical_slope_channels=meta["negative_physical_slope_channels"],
                       ignored_dummy_calibration_channels=meta["ignored_dummy_calibration_channels"],
                       minimum_channel_sd_uv=min(checked),
                       mains=side["PowerLineFrequency"] if side else (60 if ds == "chbmit" else 50))
            if ds != "bdsp":
                canonical = p.name.replace("_partial", "")
                row["upstream_hash_match"] = checks[ds].get(canonical) == row["sha256"]
                if not row["upstream_hash_match"]:
                    row["provenance"] += ";locally_modified_or_unverified"
            else:
                row["archive_sha256"] = archive_hash
                row["provenance"] += ";upstream_hash_unavailable"
            canonical_recording = (ds, p.name.replace("_partial", ""))
            if row["sha256"] in seen:
                row["exclusion"] = "Duplicate signal file by SHA256"
            elif canonical_recording in seen_recordings:
                row["exclusion"] = "Local prefix duplicates a recording already included"
            else:
                row["included"] = True
                seen.add(row["sha256"])
                seen_recordings.add(canonical_recording)
        except (ValueError, OSError, KeyError) as e:
            # Emit class/reason only, never arbitrary EDF header/free-text content.
            row["exclusion"] = str(e) if isinstance(e, ValueError) else type(e).__name__
        rows.append(row)
        print(ds, "included" if row["included"] else "excluded", row.get("duration_s", "-"),
              "s", row["exclusion"], flush=True)
    (OUT / "data_manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    from collections import Counter
    summary = {"candidates": len(rows), "included": dict(Counter(r["dataset"] for r in rows if r["included"])),
               "subjects": {ds: len({r["subject"] for r in rows if r["included"] and r["dataset"] == ds})
                            for ds in SOURCES}, "archive_sha256": archive_hash}
    (OUT / "data_validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
