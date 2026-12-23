# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2"]
# ///
"""
make_cohort_data.py -- Paper 30, pilot (run on the Mac)

Joins the 4,078 test-cohort notes with the delegate's stored Paper 24 answers
and scores each answer against the ICU record (protocol v0.1.0, sections 3-5).
Writes ~/paper30_private/paper30_cohort.jsonl.gz (contains note text).
Run it only after release 0.2.0 is published: it asks for the DOI.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

HOME, HERE = Path.home(), Path(__file__).resolve().parent
FACTS = ["vasopressor", "renal_replacement", "rbc_transfusion"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doi", required=True, help="Zenodo version DOI of release 0.2.0")
    ap.add_argument("--p8", type=Path, default=HOME / "extension_results" / "p8"
                    / "p8_per_note_fact.csv")
    ap.add_argument("--discharge", type=Path, default=HOME / "physionet.org" / "files"
                    / "mimic-iv-note" / "2.2" / "note" / "discharge.csv.gz")
    ap.add_argument("--private", type=Path, default=HOME / "paper30_private")
    a = ap.parse_args()
    if not re.fullmatch(r"10\.5281/zenodo\.\d+", a.doi) or a.doi.endswith(".25526663"):
        sys.exit("[fatal] --doi must be the DOI of release 0.2.0, like 10.5281/zenodo.12345678")
    for f in (a.p8, a.discharge, a.private):
        if not f.exists():
            sys.exit(f"[fatal] input not found: {f}")
    lock = json.loads((HERE / "locked_lists.json").read_text())
    if hashlib.sha256(a.p8.read_bytes()).hexdigest() != lock["input_sha256"]["p8_per_note_fact.csv"]:
        sys.exit("[fatal] the Paper 24 table is not the one registered in locked_lists.json")
    per = pd.read_csv(a.p8, dtype={"note_id": str}, low_memory=False)
    b = lambda c: per[c].astype(str).str.lower().eq("true")
    ref, doc = b("structured_present"), b("text_mentioned")
    per["ans"] = per["llm_answer"].astype(str).str.strip().str.lower()
    yes = per["ans"].eq("yes")
    per["label"] = "excluded"
    per.loc[ref == yes, "label"] = "right"
    per.loc[ref & doc & ~yes, "label"] = "wrong"
    v = per[per["fact"] == "vasopressor"]["label"].value_counts().to_dict()
    want = lock["paper24_counts"]
    if (v["wrong"], v["right"], len(per)) != (want["documented_vasopressor_misses"],
                                              want["correct_vasopressor_answers"],
                                              3 * want["notes"]):
        sys.exit(f"[fatal] counts differ from the registered ones: {v}")
    ans = per.pivot(index="note_id", columns="fact", values="ans")
    lab = per.pivot(index="note_id", columns="fact", values="label")
    ids = sorted(ans.index)
    print("reading discharge summaries (a few minutes)", flush=True)
    text, keep = {}, set(ids)
    for ch in pd.read_csv(a.discharge, usecols=["note_id", "text"],
                          dtype={"note_id": str}, chunksize=20_000):
        ch = ch[ch["note_id"].isin(keep)]
        text.update(zip(ch["note_id"], ch["text"].fillna("").astype(str)))
    if set(text) != keep:
        sys.exit(f"[fatal] {len(keep - set(text))} notes not found")
    out = a.private / "paper30_cohort.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for n in ids:
            fh.write(json.dumps({"note_id": n, "text": text[n],
                                 "answers": {f: ans.loc[n, f] for f in FACTS},
                                 "labels": {f: lab.loc[n, f] for f in FACTS}}) + "\n")
    print(f"{len(ids)} notes: {v['wrong']} documented misses, {v['right']} correct answers, "
          f"{v['excluded']} in neither rate\n{out}\nDONE")


if __name__ == "__main__":
    main()
