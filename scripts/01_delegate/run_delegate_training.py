# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
#   "numpy>=1.26",
#   "statsmodels>=0.14",
#   "matplotlib>=3.8",
# ]
# ///
"""
run_delegate_training.py -- Paper 30, step 2

Runs the Paper 24 delegate (qwen3:30b, P8 v2 prompt and settings) on the 3,000
locked training summaries and labels each answer for checker training.

The delegate code is not rewritten: this script imports
extension_p8_error_demand_v2.py (delegation-capacity release 1.1.0) from the
same folder and stops if its SHA-256 differs.

CHECKS BEFORE THE RUN
  1. training_notes.csv has the hash registered in locks/locked_lists.json
  2. the model digest is the one used in Paper 24
  3. the delegate repeats its stored answers on 20 Paper 24 notes (60 answers)

LABELS (protocol v0.1.0, section 4)
  wrong     answer "no", treatment in the ICU record and documented
  right     answer matches the ICU record
  excluded  the note cannot settle it, or no valid answer

WRITES to --private/training_delegate (contains MIMIC identifiers; never
publish): llm_cache.jsonl, training_labels.csv, manifest.json, summary.txt.
The run is resumable: start it again and it continues.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
P8_FILE = HERE / "extension_p8_error_demand_v2.py"
P8_SHA = "1f23cfcc66c85e497bfd7e09777822e48d0fa5de0f2249773a700412df493f7f"
DIGEST = "ad815644918f"
if not P8_FILE.exists():
    sys.exit(f"[fatal] {P8_FILE.name} must be in the same folder as this script")
if hashlib.sha256(P8_FILE.read_bytes()).hexdigest() != P8_SHA:
    sys.exit(f"[fatal] {P8_FILE.name} is not the Paper 24 release version")

import pandas as pd  # noqa: E402
import extension_p8_error_demand_v2 as p8  # noqa: E402

HOME = Path.home()
log = p8.log


def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().eq("true")


def bridge(args, out: Path) -> None:
    """The delegate must repeat 60 stored answers under today's software."""
    done = out / "bridge_ok.json"
    if done.exists():
        log("     repeat check: passed earlier")
        return
    per = pd.read_csv(args.p8_table, dtype={"note_id": str}, low_memory=False)
    ids = random.Random(20261222).sample(sorted(per["note_id"].unique()), 20)
    sub = per[per["note_id"].isin(ids)]
    notes = p8.load_notes(args.mimic_note, set(sub["hadm_id"].astype("int64")))
    text = dict(zip(notes["note_id"].astype(str), notes["text"]))
    if not set(ids) <= set(text):
        sys.exit("[fatal] repeat check: Paper 24 notes not found")
    old = {(r.note_id, r.fact): str(r.llm_answer).strip().lower()
           for r in sub.itertuples()}
    differ = 0
    for nid in ids:
        ans = p8.ask_llm(args.ollama_url, args.model, text[nid], args.num_ctx,
                         args.seed, args.timeout)["answers"]
        differ += sum(ans[f] != old[(nid, f)] for f in p8.FACT_ORDER)
    log(f"     repeat check: {60 - differ} of 60 answers identical to Paper 24")
    if differ:
        sys.exit("[fatal] the delegate does not repeat its Paper 24 answers. "
                 "The run was not started. Send this output to Claude.")
    done.write_text(json.dumps({"identical": 60, "utc": datetime.now(
        timezone.utc).isoformat(timespec="seconds")}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper 30 delegate run, training set")
    ap.add_argument("--private", type=Path, default=HOME / "paper30_private")
    ap.add_argument("--lock", type=Path, default=HOME / "Downloads" /
                    "delegate-oversight-mimic_r2" / "locks" / "locked_lists.json")
    ap.add_argument("--p8-table", type=Path, default=HOME / "extension_results" /
                    "p8" / "p8_per_note_fact.csv")
    ap.add_argument("--mimic-root", type=Path, default=p8.DEF_MIMIC_ROOT)
    ap.add_argument("--mimic-note", type=Path, default=p8.DEF_MIMIC_NOTE)
    ap.add_argument("--ollama-url", default=p8.DEF_OLLAMA)
    args = ap.parse_args()
    # Paper 24 settings, fixed
    args.model, args.num_ctx, args.seed, args.timeout = p8.DEF_MODEL, 32768, 42, 900

    f_list = args.private / "training_notes.csv"
    absent = [str(f) for f in (f_list, args.lock, args.p8_table, args.mimic_root,
                               args.mimic_note) if not f.exists()]
    if absent:
        sys.exit("[fatal] input not found:\n  " + "\n  ".join(absent))
    out = args.private / "training_delegate"
    out.mkdir(parents=True, exist_ok=True)

    log("1/5  checks")
    tr = pd.read_csv(f_list, dtype={"note_id": str})
    want = json.loads(args.lock.read_text())["training_set"][
        "sha256_note_ids_in_draw_order"]
    got = hashlib.sha256(("\n".join(tr["note_id"]) + "\n").encode()).hexdigest()
    if got != want:
        sys.exit("[fatal] training_notes.csv does not match locked_lists.json")
    log(f"     training list: {len(tr)} notes, hash matches the lock")
    man = p8.ollama_manifest(args.ollama_url, args.model)
    dig = str(man.get("digest")).removeprefix("sha256:")
    log(f"     Ollama {man.get('ollama_version')}, {args.model}, digest {dig[:12]}")
    if not dig.startswith(DIGEST):
        sys.exit(f"[fatal] model digest differs from Paper 24 ({DIGEST})")
    p8.check_prompt_stamp(out)
    bridge(args, out)

    log("\n2/5  training notes")
    hadm = set(tr["hadm_id"].astype("int64"))
    notes = p8.load_notes(args.mimic_note, hadm)
    notes["note_id"] = notes["note_id"].astype(str)
    if set(notes["note_id"]) != set(tr["note_id"]):
        sys.exit("[fatal] loaded notes differ from the locked list")

    log("\n3/5  delegate run")
    order = sorted(notes["note_id"])
    random.Random(args.seed).shuffle(order)
    cache_path = out / "llm_cache.jsonl"
    p8.run_llm(notes, args, cache_path, order)
    cache = p8.read_cache(cache_path)
    if not set(order) <= set(cache):
        sys.exit(f"[fatal] {len(set(order) - set(cache))} notes without an answer; "
                 f"start the script again")

    log("\n4/5  ICU record and labels")
    items = p8.resolve_itemids(args.mimic_root, out)
    struct = p8.structured_presence(args.mimic_root, items, hadm)
    per = p8.mention_flags(notes).merge(struct, on=["hadm_id", "fact"], how="left")
    per["structured_present"] = as_bool(per["structured_present"])
    per["text_mentioned"] = as_bool(per["text_mentioned"])
    per = per.merge(tr[["note_id", "subject_id"]], on="note_id", how="left")
    per["llm_answer"] = [cache[n]["answers"].get(f)
                         for n, f in zip(per["note_id"], per["fact"])]
    trunc = pd.Series([bool(cache[n].get("possibly_truncated"))
                       for n in per["note_id"]], index=per.index)
    ref, doc = per["structured_present"], per["text_mentioned"]
    yes, valid = per["llm_answer"].eq("yes"), per["llm_answer"].isin(["yes", "no"])
    per["label"] = "excluded"
    per.loc[valid & (ref == yes), "label"] = "right"
    per.loc[valid & ref & doc & ~yes, "label"] = "wrong"
    per.loc[trunc, "label"] = "excluded"
    per["possibly_truncated"] = trunc
    per.to_csv(out / "training_labels.csv", index=False)

    log("\n5/5  summary")
    tab = (pd.crosstab(per["fact"], per["label"])
           .reindex(index=p8.FACT_ORDER, columns=["wrong", "right", "excluded"],
                    fill_value=0))
    v = per["fact"].eq("vasopressor")
    dpos = int((v & ref & doc & valid).sum())
    miss = int((v & ref & doc & valid & ~yes).sum())
    lines = [tab.to_string(), "",
             f"vasopressor documented positives {dpos}, missed {miss} "
             f"({100 * miss / dpos:.1f}%; Paper 24 cohort 33.3%)" if dpos else
             "no documented vasopressor positives",
             f"answers that did not parse {int((~valid).sum())}",
             f"notes possibly truncated {int(trunc[v].sum())}"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    for ln in lines:
        log(ln)
    (out / "manifest.json").write_text(json.dumps({
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "p8_sha256": P8_SHA, "prompt_sha256_16": p8.prompt_sha(), "ollama": man,
        "num_ctx": args.num_ctx, "seed": args.seed, "n_notes": len(order),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2, default=str) + "\n")
    log(f"\nprivate, never publish:  {out}")
    log("DONE")


if __name__ == "__main__":
    main()
