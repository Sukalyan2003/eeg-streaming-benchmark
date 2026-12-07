"""Import a fixed additional CHB-MIT sample and official event annotations.

Selection is defined before evaluating these files: first available recordings of chb08 and
chb12 (missing from original results), and first seizure-containing recording for
subjects chb01, chb02, chb03, chb05. Downloaded data are never redistributed.
"""
import hashlib
import json
import urllib.request
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "revision_data" / "chbmit"
SOURCES = ROOT / "results" / "revision" / "sources"
URL = "https://physionet.org/files/chbmit/1.0.0/"


def download(rel, destination):
    base="https://physionet-open.s3.amazonaws.com/chbmit/1.0.0/" if rel.endswith(".edf") else URL
    temporary=destination.with_suffix(destination.suffix+".download")
    with urllib.request.urlopen(base + quote(rel,safe="/"), timeout=60) as r:
        with temporary.open("wb") as f:
            while block := r.read(1024 * 1024):
                f.write(block)
    temporary.replace(destination)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    SOURCES.mkdir(parents=True, exist_ok=True)
    seizures = SOURCES / "CHB_RECORDS_WITH_SEIZURES.txt"
    if not seizures.exists():
        download("RECORDS-WITH-SEIZURES", seizures)
    records = seizures.read_text().splitlines()
    checks = {}
    for line in (SOURCES / "chbmit_SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        checks[name.strip()] = digest
    # Some cases have no _01 file. Select from the authoritative file inventory.
    selected = [sorted(r for r in checks if r.startswith(subject + "/") and r.endswith(".edf"))[0]
                for subject in ["chb08", "chb12"]]
    for subject in ["chb01", "chb02", "chb03", "chb05"]:
        selected.append(sorted(r for r in records if r.startswith(subject + "/"))[0])
        target = SOURCES / f"{subject}-summary.txt"
        if not target.exists():
            download(f"{subject}/{subject}-summary.txt", target)
    (SOURCES / "additional_chb_selection.json").write_text(json.dumps({
        "rule": "first available missing-subject recordings plus first annotated seizure recording for fixed subjects",
        "files": selected,
    }, indent=2) + "\n")
    def import_record(rel):
        dest = DEST / Path(rel).name
        original = ROOT / "data" / dest.name
        if original.exists():
            dest = original
        def digest_of(p):
            with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
        if not dest.exists() or digest_of(dest)!=checks[rel]:download(rel,dest)
        digest=digest_of(dest)
        if checks[rel] != digest:
            raise ValueError("Downloaded recording does not match published checksum")
        print(Path(rel).name, "verified", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(import_record,selected))
    (SOURCES / "additional_chb_selection.json").write_text(json.dumps({
        "rule": "first missing-subject recordings plus first annotated seizure recording for fixed subjects",
        "files": selected,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
