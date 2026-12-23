# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2"]
# ///
"""
make_training_data.py -- Paper 30, step 3 (run on the Mac)

Joins the 3,000 locked training notes with the delegate's answers and labels
into one file for the Spark. Test-cohort notes are not read or written.
Writes ~/paper30_private/paper30_training.jsonl.gz (contains note text).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HOME, HERE = Path.home(), Path(__file__).resolve().parent
FACTS = ["vasopressor", "renal_replacement", "rbc_transfusion"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--private", type=Path, default=HOME / "paper30_private")
    ap.add_argument("--discharge", type=Path, default=HOME / "physionet.org" / "files"
                    / "mimic-iv-note" / "2.2" / "note" / "discharge.csv.gz")
    a = ap.parse_args()
    f_ids = a.private / "training_notes.csv"
    f_lab = a.private / "training_delegate" / "training_labels.csv"
    absent = [str(f) for f in (f_ids, f_lab, a.discharge) if not f.exists()]
    if absent:
        sys.exit("[fatal] input not found:\n  " + "\n  ".join(absent))
    ids = pd.read_csv(f_ids, dtype={"note_id": str})["note_id"].tolist()
    lock = json.loads((HERE / "locked_lists.json").read_text())["training_set"]
    if hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest() != \
            lock["sha256_note_ids_in_draw_order"]:
        sys.exit("[fatal] training_notes.csv does not match locked_lists.json")
    lab = pd.read_csv(f_lab, dtype={"note_id": str})
    lab = lab.set_index(["note_id", "fact"])
    if len(lab) != 3 * len(ids) or lab["llm_answer"].isna().any():
        sys.exit("[fatal] training_labels.csv is not complete")
    print("reading discharge summaries (a few minutes)", flush=True)
    want, text = set(ids), {}
    for ch in pd.read_csv(a.discharge, usecols=["note_id", "text"],
                          dtype={"note_id": str}, chunksize=20_000):
        ch = ch[ch["note_id"].isin(want)]
        text.update(zip(ch["note_id"], ch["text"].fillna("").astype(str)))
    if set(text) != want:
        sys.exit(f"[fatal] {len(want - set(text))} notes not found")
    out = a.private / "paper30_training.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for n in ids:
            fh.write(json.dumps({
                "note_id": n, "text": text[n],
                "answers": {f: lab.loc[(n, f), "llm_answer"] for f in FACTS},
                "labels": {f: lab.loc[(n, f), "label"] for f in FACTS}}) + "\n")
    print(f"{len(ids)} notes, {out.stat().st_size / 1e6:.0f} MB\n{out}\nDONE")


if __name__ == "__main__":
    main()
