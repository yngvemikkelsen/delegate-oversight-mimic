# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "tokenizers==0.23.3",
#   "numpy==2.5.5",
#   "peft==0.22.0",
#   "accelerate==1.16.0",
# ]
# ///
"""
run_pilot.py -- Paper 30, pilot (run on the DGX Spark)

Stage A  the three untrained checkers review all 4,078 test-cohort notes.
         The go rule is applied: at least one arm catches >= 50% of the
         documented vasopressor misses and flags <= 10% of the correct answers.
Stage B  each checker is fine-tuned (seed 42) on 2,700 training notes and
         reviews the 4,078 notes. The rule is applied to all six arms.
         Stage B always runs: on an early go, seed 42 is part of the main study.

The prompt, the scoring and the data split come from checker_core.py, the file
used in the technical test; settings come from settings_v0.2.0.json.

Only totals are printed. Per-note results go to the folder SEALED_per_note;
the physician reader does not open it until his reading is complete.
Every step resumes where it stopped: run the same command again.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import checker_core as core

HOME, HERE = Path.home(), Path(__file__).resolve().parent
S = json.loads((HERE / "settings_v0.2.0.json").read_text())
LOCK = json.loads((HERE / "locked_lists.json").read_text())
N_MISS = LOCK["paper24_counts"]["documented_vasopressor_misses"]
N_RIGHT = LOCK["paper24_counts"]["correct_vasopressor_answers"]
N_NOTES = LOCK["paper24_counts"]["notes"]
log = core.log
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_cohort(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        recs = [json.loads(x) for x in fh]
    lab = [r["labels"]["vasopressor"] for r in recs]
    if (len(recs), lab.count("wrong"), lab.count("right")) != (N_NOTES, N_MISS, N_RIGHT):
        sys.exit("[fatal] cohort file does not have the registered counts")
    return recs


def passes_rule(c: dict) -> bool:
    return (c["caught"] >= S["rule"]["min_catch"] * c["misses"]
            and c["flagged"] <= S["rule"]["max_false_flag"] * c["correct"])


def line(name: str, c: dict) -> str:
    return (f"{name:<22} caught {c['caught']:>4}/{c['misses']} = {100*c['caught']/c['misses']:5.1f}%   "
            f"false flags {c['flagged']:>4}/{c['correct']} = {100*c['flagged']/c['correct']:5.1f}%   "
            f"{'MEETS BOTH LIMITS' if passes_rule(c) else 'does not meet both'}")


# ----------------------------------------------------------------- model
def load_model(family: str, a):
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    path, commit = core.snapshot(a.models[family], offline=True)
    want = S["models"][family]["commit"]
    if commit != "local" and not commit.startswith(want):
        raise RuntimeError(f"{family}: model commit {commit} is not the registered {want}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not a.allow_cpu:
        raise RuntimeError("no GPU visible to torch")
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.92)
    if family == "gptoss":
        core.fast_gptoss_attention()
    cfg = AutoConfig.from_pretrained(path)
    cls = (transformers.AutoModelForMultimodalLM if family == "gemma4"
           else transformers.AutoModelForCausalLM)
    kw = {"dtype": torch.bfloat16, "device_map": {"": dev}}
    if getattr(cfg, "quantization_config", None):
        kw["quantization_config"] = transformers.Mxfp4Config(dequantize=True)
    t0 = time.time()
    model = cls.from_pretrained(path, **kw)
    log(f"   loaded in {(time.time()-t0)/60:.1f} min")
    return model, core.Codec(AutoTokenizer.from_pretrained(path), family)


def score_all(model, codec, recs: list[dict], path: Path, label: str) -> list[dict]:
    """Scores in blocks and appends each block, so that a stop loses little."""
    done = {}
    if path.exists():
        for x in path.read_text().splitlines():
            try:
                r = json.loads(x)
                done[r["note_id"]] = r
            except json.JSONDecodeError:        # half-written last line
                pass
        path.write_text("".join(json.dumps(r) + "\n" for r in done.values()))
    todo = [r for r in recs if r["note_id"] not in done]
    if done:
        log(f"   {label}: {len(done)} notes scored earlier, {len(todo)} to do")
    t0, block = time.time(), 50
    for i in range(0, len(todo), block):
        out = core.score(model, codec, todo[i:i + block], every=10**9)
        with path.open("a") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in out))
        done.update((r["note_id"], r) for r in out)
        n = i + len(out)
        if n % 500 == 0 or n == len(todo):
            s = (time.time() - t0) / n
            log(f"   {label}: {len(done)}/{len(recs)}, {s:.1f} s/note, "
                f"{s*(len(todo)-n)/3600:.1f} h left")
    return [done[r["note_id"]] for r in recs]


# ----------------------------------------------------------------- training
def fine_tune(model, codec, recs: list[dict], seed: int, ck: Path) -> dict:
    import torch
    import torch.nn.functional as F
    t = S["training"]
    order = []
    for p in range(t["passes"]):
        o = list(range(len(recs)))
        random.Random(f"{seed}-{p}").shuffle(o)
        order += [o[i:i + t["notes_per_update"]] for i in range(0, len(o), t["notes_per_update"])]
    n_up, warm = len(order), t["warmup_updates"]
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    opt = torch.optim.AdamW(params, lr=t["learning_rate"], weight_decay=0.0)
    start, hist = 0, []
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for n, p in named:
                p.copy_(c["weights"][n].to(p.device))
        opt.load_state_dict(c["opt"])
        start, hist = c["update"], c["loss"]
        log(f"   continuing the fine-tune at update {start}/{n_up}")
    model.train()
    dev, t0, toks, buf = params[0].device, time.time(), 0, []
    for u in range(start + 1, n_up + 1):
        group = order[u - 1]
        for j in group:
            rec = recs[j]
            ids, pos, gold = codec.prompt_ids(rec), [], []
            for f, lead in zip(core.FACTS, codec.lead):
                ids = ids + lead
                lab = rec["labels"][f]
                if lab != "excluded":
                    pos.append(len(ids) - 1)
                    gold.append(codec.wrong if lab == "wrong" else codec.right)
                ids = ids + [codec.wrong if lab == "wrong" else codec.right]
            toks += len(ids)
            if not pos:
                continue
            o = model(input_ids=torch.tensor([ids], device=dev),
                      attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=dev),
                      use_cache=False, logits_to_keep=torch.tensor(pos, device=dev))
            loss = F.cross_entropy(o.logits[0].float(), torch.tensor(gold, device=dev))
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            (loss / len(group)).backward()
            buf.append(loss.item())
        lr = t["learning_rate"] * min(u / warm, (n_up - u + 1) / max(1, n_up - warm + 1), 1.0)
        for g in opt.param_groups:
            g["lr"] = lr
        gn = float(torch.nn.utils.clip_grad_norm_(params, t["clip"]))
        if not math.isfinite(gn):
            raise RuntimeError("non-finite gradient")
        opt.step()
        opt.zero_grad(set_to_none=True)
        if u % 25 == 0 or u == n_up:
            hist.append([u, sum(buf) / max(1, len(buf))])
            buf, s = [], time.time() - t0
            log(f"      update {u}/{n_up}  loss {hist[-1][1]:.3f}  {toks/s:.0f} tokens/s  "
                f"{s/(u-start)*(n_up-u)/3600:.1f} h left")
        if u % 50 == 0 or u == n_up:
            tmp = ck.with_suffix(".tmp")
            torch.save({"update": u, "loss": hist, "opt": opt.state_dict(),
                        "weights": {n: p.detach().cpu() for n, p in named}}, tmp)
            os.replace(tmp, ck)
    return {"updates": n_up, "loss": hist}


# ----------------------------------------------------------------- one arm
def run_arm(arm: str, family: str, a) -> None:
    import peft
    import torch
    import transformers
    cohort = load_cohort(a.cohort)
    model, codec = load_model(family, a)
    r = {"arm": arm, "family": family, "commit": S["models"][family]["commit"]}
    if arm == "tuned":
        seed, t = a.seed, S["training"]
        tr, va = core.split(core.load_data(a.data), seed)
        r["seed"] = seed
        torch.manual_seed(seed)
        model.config.use_cache = False
        model = peft.get_peft_model(model, peft.LoraConfig(
            target_modules=core.TARGETS, bias="none", task_type="CAUSAL_LM",
            r=t["lora_r"], lora_alpha=t["lora_alpha"], lora_dropout=0.0))
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        log(f"   fine-tuning on {len(tr)} training notes, {t['passes']} passes, seed {seed}")
        r["training"] = fine_tune(model, codec, tr, seed, a.out / f"checkpoint_{family}_s{seed}.pt")
        model.gradient_checkpointing_disable()
        model.save_pretrained(a.out / f"adapter_{family}_s{seed}")
        r["validation"] = core.tally(va, score_all(
            model, codec, va, a.sealed / f"validation_{family}_s{seed}.jsonl", "validation"))
    name = a.arm_name(arm, family)
    sc = score_all(model, codec, cohort, a.sealed / f"{name}.jsonl", "test cohort")
    r["cohort"] = core.tally(cohort, sc)
    r["software"] = {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__,
                     "unit": platform.node(), "gpu": torch.cuda.is_available()}
    r["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    (a.out / f"result_{name}.json").write_text(json.dumps(r, indent=2) + "\n")
    log("   " + line(name, r["cohort"]))


# ----------------------------------------------------------------- verdict
def verdict(a, stage: str) -> None:
    out, res = ["", "=" * 100, f"PAPER 30 PILOT, {stage}", ""], {}
    for arm in ("untrained", "tuned"):
        for fam in a.models:
            n = a.arm_name(arm, fam)
            f = a.out / f"result_{n}.json"
            if f.exists():
                res[n] = json.loads(f.read_text())["cohort"]
                out.append(line(n, res[n]))
            elif arm == "untrained" or stage == "ALL SIX ARMS":
                out.append(f"{n:<22} NOT AVAILABLE")
    need = math.ceil(S["rule"]["min_catch"] * N_MISS)
    most = math.floor(S["rule"]["max_false_flag"] * N_RIGHT)
    out += ["", f"Rule: at least one arm catches {need} or more of {N_MISS} and flags "
                f"{most} or fewer of {N_RIGHT}."]
    if any(passes_rule(c) for c in res.values()):
        out += ["DECISION: GO"]
    elif len(res) == 2 * len(a.models):
        out += ["DECISION: NO-GO"]
    else:
        out += ["DECISION: NOT YET. Not all six arms are available, and none so far meets both limits."]
    out += ["=" * 100]
    (a.out / "verdict.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doi", required=True, help="Zenodo version DOI of release 0.2.0")
    ap.add_argument("--cohort", type=Path, default=HOME / "paper30" / "paper30_cohort.jsonl.gz")
    ap.add_argument("--data", type=Path, default=HOME / "paper30" / "paper30_training.jsonl.gz")
    ap.add_argument("--out", type=Path, default=HOME / "paper30" / "pilot")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--one", nargs=2, metavar=("ARM", "FAMILY"))
    ap.add_argument("--models-json", help="testing only")
    ap.add_argument("--allow-cpu", action="store_true", help="testing only")
    a = ap.parse_args()
    if not re.fullmatch(r"10\.5281/zenodo\.\d+", a.doi) or a.doi.endswith(".25526663"):
        sys.exit("[fatal] --doi must be the DOI of release 0.2.0, like 10.5281/zenodo.12345678")
    a.models = json.loads(a.models_json) if a.models_json else {f: m["repo"] for f, m in S["models"].items()}
    a.arm_name = lambda arm, fam: f"{fam}_untrained" if arm == "untrained" else f"{fam}_tuned_s{a.seed}"
    a.sealed = a.out / "SEALED_per_note"
    a.sealed.mkdir(parents=True, exist_ok=True)
    if a.one:
        try:
            run_arm(*a.one, a)
        except Exception:                       # noqa: BLE001
            print(traceback.format_exc(), flush=True)
            sys.exit(1)
        return
    for f in (a.cohort, a.data):
        if not f.exists():
            sys.exit(f"[fatal] data file not found: {f}")
    if sha(HERE / "checker_core.py") != S["checker_core_sha256"]:
        sys.exit("[fatal] checker_core.py is not the registered file")
    man = {"doi": a.doi, "settings_sha256": sha(HERE / "settings_v0.2.0.json"),
           "script_sha256": sha(__file__), "cohort_sha256": sha(a.cohort),
           "training_sha256": sha(a.data)}
    fm = a.out / "manifest.json"
    if fm.exists() and json.loads(fm.read_text()) != man:
        sys.exit("[fatal] settings, code or data changed since this pilot started")
    fm.write_text(json.dumps(man, indent=2) + "\n")
    load_cohort(a.cohort), core.load_data(a.data)
    log(f"registration {a.doi}; {N_NOTES} test notes, {N_MISS} documented misses, {N_RIGHT} correct answers")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    for arm, stage in (("untrained", "STAGE A: UNTRAINED CHECKERS"), ("tuned", "ALL SIX ARMS")):
        for fam in a.models:
            n = a.arm_name(arm, fam)
            if (a.out / f"result_{n}.json").exists():
                log(f"{n}: finished earlier, skipped")
                continue
            log(f"{n}: start")
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--one", arm, fam]
            with (a.out / f"{n}.log").open("a") as fh:
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
                for ln in p.stdout:
                    fh.write(ln)
                    fh.flush()
                    if ln.startswith("["):
                        print(ln, end="", flush=True)
                if p.wait():
                    log(f"{n}: FAILED (exit {p.returncode}), see {a.out / (n + '.log')}; continuing")
        verdict(a, stage)


if __name__ == "__main__":
    main()
