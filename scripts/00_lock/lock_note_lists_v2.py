# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
# ]
# ///
"""
lock_note_lists_v2.py -- Paper 30, protocol v0.1.0

Draws the note lists of the study once, before any checker is trained or run,
and writes their SHA-256 hashes to the repository.

READS (no note text is kept)
  p8_per_note_fact.csv         Paper 24, P8 v2 run (delegate answers)
  review_key.csv               Paper 24, the 240 notes of the blinded reading
  paper18_phase1_acuity.csv    disturbance composite (source cohort)
  icustays.csv.gz              MIMIC-IV 3.1
  discharge.csv.gz             MIMIC-IV-Note 2.2 (identifiers only)

WRITES, private (--private; contains MIMIC identifiers, never publish)
  reading_set.csv              1,462 notes in reading order; columns
                               order, note_id, shared_300
  training_notes.csv           3,000 notes of patients outside the cohort

WRITES, public (locks/ in this repository; counts and hashes only)
  locked_lists.json

SELECTION
  Each candidate gets the key SHA-256("<seed>|<list>|<id>"). Candidates are
  sorted by key and the first n are taken. The result does not depend on the
  version of any library.

The script stops if the Paper 24 table does not reproduce the published
counts, and refuses to overwrite a list that exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HOME = Path.home()
RES = HOME / "extension_results"
REPO = Path(__file__).resolve().parents[2]
SEED = 20261222
READING_QUOTA = {0: 511, 1: 375, 2: 322, 3: 254}
SHARED_QUOTA = {0: 105, 1: 77, 2: 66, 3: 52}
N_TRAIN = 3000
MIN_LOS_DAYS = 3.0
EXPECT = {"notes": 4078, "documented_vasopressor_misses": 565,
          "notes_per_quartile": [1308, 1080, 915, 775]}


def log(m: str = "") -> None:
    print(m, flush=True)


def need(path: Path, cols: set[str], have) -> None:
    miss = cols - set(have)
    if miss:
        sys.exit(f"[fatal] {path} lacks columns {sorted(miss)}; has {list(have)}")


def find_table(root: Path, name: str) -> Path:
    hits = [p for ext in (".csv.gz", ".csv") for p in root.rglob(f"{name}{ext}")]
    if not hits:
        sys.exit(f"[fatal] table '{name}' not found under {root}")
    return sorted(hits, key=lambda p: (len(p.parts), str(p)))[0]


def key(name: str, ident) -> str:
    return hashlib.sha256(f"{SEED}|{name}|{ident}".encode()).hexdigest()


def draw(ids, name: str, n: int | None = None) -> list:
    ranked = sorted(ids, key=lambda i: key(name, i))
    return ranked if n is None else ranked[:n]


def sha_lines(lines) -> str:
    return hashlib.sha256(("\n".join(map(str, lines)) + "\n").encode()).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def to_bool(s: pd.Series, col: str) -> pd.Series:
    m = s.astype(str).str.strip().str.lower().map({"true": True, "false": False})
    if m.isna().any():
        sys.exit(f"[fatal] column {col} has values other than True/False")
    return m.astype(bool)


def main() -> None:
    ap = argparse.ArgumentParser(description="Lock the Paper 30 note lists")
    ap.add_argument("--p8", type=Path, default=RES / "p8" / "p8_per_note_fact.csv")
    ap.add_argument("--review-key", type=Path,
                    default=RES / "p8_adjudication" / "key" / "review_key.csv")
    ap.add_argument("--acuity", type=Path, default=HOME / "projects" / "BCST" /
                    "paper18_results" / "paper18_phase1_acuity.csv")
    ap.add_argument("--mimic-root", type=Path,
                    default=HOME / "physionet.org" / "files" / "mimiciv" / "3.1")
    ap.add_argument("--mimic-note", type=Path, default=HOME / "physionet.org" /
                    "files" / "mimic-iv-note" / "2.2" / "note")
    ap.add_argument("--private", type=Path, default=HOME / "paper30_private")
    ap.add_argument("--locks", type=Path, default=REPO / "locks")
    a = ap.parse_args()

    f_read = a.private / "reading_set.csv"
    f_train = a.private / "training_notes.csv"
    f_lock = a.locks / "locked_lists.json"
    for f in (f_read, f_train, f_lock):
        if f.exists():
            sys.exit(f"[fatal] {f} exists. The lists are drawn once.")
    if REPO in a.private.resolve().parents or a.private.resolve() == REPO:
        sys.exit("[fatal] --private is inside the repository. Choose another folder.")
    absent = [str(f) for f in (a.p8, a.review_key, a.acuity, a.mimic_root,
                               a.mimic_note) if not f.exists()]
    if absent:
        sys.exit("[fatal] input not found:\n  " + "\n  ".join(absent))
    f_icu = find_table(a.mimic_root, "icustays")
    f_dis = find_table(a.mimic_note, "discharge")

    # --- Paper 24 table -----------------------------------------------------
    log("1/4  checking the Paper 24 table")
    per = pd.read_csv(a.p8, dtype={"note_id": str}, low_memory=False)
    need(a.p8, {"note_id", "hadm_id", "subject_id", "q_num", "fact",
                "structured_present", "text_mentioned", "llm_answer",
                "possibly_truncated"}, per.columns)
    for c in ("structured_present", "text_mentioned", "possibly_truncated"):
        per[c] = to_bool(per[c], c)
    v = per[per["fact"] == "vasopressor"].copy()
    ans = v["llm_answer"].astype(str).str.strip().str.lower()
    if v["note_id"].duplicated().any():
        sys.exit("[fatal] duplicate note_id in the vasopressor rows")
    if not ans.isin(["yes", "no"]).all():
        sys.exit("[fatal] vasopressor answers other than yes/no")
    if v["possibly_truncated"].any():
        sys.exit("[fatal] truncated notes present; Paper 24 reported none")
    ref, doc, yes = v["structured_present"], v["text_mentioned"], ans == "yes"
    counts = {
        "notes": int(len(v)),
        "notes_per_quartile": [int((v["q_num"] == q).sum()) for q in range(4)],
        "documented_vasopressor_misses": int((ref & doc & ~yes).sum()),
        "undocumented_vasopressor_misses": int((ref & ~doc & ~yes).sum()),
        "vasopressor_yes_without_icu_record": int((~ref & yes).sum()),
        "correct_vasopressor_answers": int((ref == yes).sum()),
        "correct_answers_no_with_flagged_mention": int((~ref & doc & ~yes).sum()),
    }
    for k, want in EXPECT.items():
        if counts[k] != want:
            sys.exit(f"[fatal] {k}: found {counts[k]}, Paper 24 has {want}. "
                     f"This is not the P8 v2 table.")
    for k, x in counts.items():
        log(f"     {k:<42} {x}")

    # --- reading set --------------------------------------------------------
    log("2/4  drawing the reading set")
    rk = pd.read_csv(a.review_key, dtype={"note_id": str})
    need(a.review_key, {"note_id"}, rk.columns)
    seen = set(rk["note_id"])
    if len(seen) != 240 or not seen <= set(v["note_id"]):
        sys.exit(f"[fatal] {a.review_key}: expected 240 P8 notes, found {len(seen)}")
    reading, shared = [], set()
    for q, n in READING_QUOTA.items():
        got = draw(v.loc[v["q_num"] == q, "note_id"], "reading", n)
        if len(got) != n:
            sys.exit(f"[fatal] quartile {q + 1}: {len(got)} notes, need {n}")
        reading += got
        shared |= set(draw(got, "shared", SHARED_QUOTA[q]))
    reading = draw(reading, "order")
    rd = pd.DataFrame({"order": range(1, len(reading) + 1), "note_id": reading})
    rd["shared_300"] = rd["note_id"].isin(shared)
    n_seen = int(rd["note_id"].isin(seen).sum())   # count only: most of the
    # 240 were misses, so a per-note flag would unblind the reader
    log(f"     reading set {len(rd)}, shared {len(shared)}")

    # --- training notes -----------------------------------------------------
    log("3/4  finding training patients outside the cohort")
    ac = pd.read_csv(a.acuity, usecols=["stay_id"])
    icu = pd.read_csv(f_icu, usecols=["subject_id", "hadm_id", "stay_id", "los"])
    blocked = (set(icu.loc[icu["stay_id"].isin(ac["stay_id"]), "subject_id"])
               | set(per["subject_id"].astype("int64")))
    n_stays = icu.groupby("hadm_id")["stay_id"].transform("nunique")
    cand = icu[(n_stays == 1) & (icu["los"] >= MIN_LOS_DAYS)
               & ~icu["subject_id"].isin(blocked)]
    log(f"     reading identifiers from {f_dis.name} (a few minutes)")
    parts = []
    for ch in pd.read_csv(f_dis, usecols=["note_id", "hadm_id", "text"],
                          dtype={"note_id": str}, chunksize=20_000,
                          low_memory=False):
        ch = ch.dropna(subset=["hadm_id"])
        ch = ch.assign(hadm_id=ch["hadm_id"].astype("int64"),
                       n_chars=ch["text"].fillna("").astype(str).str.len())
        ch = ch[ch["hadm_id"].isin(cand["hadm_id"])]
        parts.append(ch[["note_id", "hadm_id", "n_chars"]])
    nt = (pd.concat(parts, ignore_index=True)
          .sort_values(["n_chars", "note_id"], ascending=[False, True])
          .drop_duplicates("hadm_id"))
    nt = nt.merge(cand[["hadm_id", "subject_id"]], on="hadm_id", how="inner")
    # one admission per patient, then N_TRAIN patients
    nt["k"] = [key("admission", h) for h in nt["hadm_id"]]
    nt = nt.sort_values("k").drop_duplicates("subject_id").drop(columns="k")
    log(f"     eligible admissions {len(cand)}; patients with a summary {len(nt)}")
    if len(nt) < N_TRAIN:
        sys.exit(f"[fatal] only {len(nt)} eligible patients; need {N_TRAIN}. "
                 f"Nothing was written.")
    pick = draw(nt["subject_id"], "training", N_TRAIN)
    tr = nt.set_index("subject_id").loc[pick].reset_index()
    if set(tr["subject_id"]) & blocked or set(tr["note_id"]) & set(v["note_id"]):
        sys.exit("[fatal] training list overlaps the cohort")
    tr = tr[["note_id", "hadm_id", "subject_id"]]

    # --- write --------------------------------------------------------------
    log("4/4  writing")
    a.private.mkdir(parents=True, exist_ok=True)
    a.locks.mkdir(parents=True, exist_ok=True)
    rd.to_csv(f_read, index=False)
    tr.to_csv(f_train, index=False)
    lock = {
        "protocol_version": "0.1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "script_sha256": sha_file(Path(__file__).resolve()),
        "input_sha256": {"p8_per_note_fact.csv": sha_file(a.p8),
                         "paper18_phase1_acuity.csv": sha_file(a.acuity),
                         f_icu.name: sha_file(f_icu)},
        "paper24_counts": counts,
        "reading_set": {"n": len(rd), "per_quartile": list(READING_QUOTA.values()),
                        "sha256_note_ids_in_reading_order": sha_lines(rd["note_id"]),
                        "n_seen_in_paper24": n_seen},
        "shared_subset": {"n": len(shared),
                          "per_quartile": list(SHARED_QUOTA.values()),
                          "sha256_note_ids_sorted": sha_lines(sorted(shared))},
        "training_set": {"n": len(tr), "eligible_patients": len(nt),
                         "sha256_note_ids_in_draw_order": sha_lines(tr["note_id"])},
    }
    f_lock.write_text(json.dumps(lock, indent=2) + "\n")
    log(f"\nprivate, never publish:  {f_read}\n                         {f_train}")
    log(f"publish with v0.1.0:     {f_lock}")
    log("DONE")


if __name__ == "__main__":
    main()
