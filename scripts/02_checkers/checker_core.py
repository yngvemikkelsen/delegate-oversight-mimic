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
checker_core.py -- Paper 30: prompt, scoring and data split of the checkers.
Run directly, it is the technical test of step 3 (version 2): short test of the three checkers on
training-set notes only (run on the DGX Spark)

For each checker, in its own process:
  1. load it in bfloat16
  2. untrained: check the delegate's answers on 100 validation notes
  3. fine-tune LoRA adapters on 160 training notes (20 updates)
  4. check the same 100 notes again
Then it prints speeds, memory and the projected time of the pilot.

No test-cohort note is on the Spark in this step, and the script refuses a data
file whose note list is not the locked training list. No note text is printed.
The 100-note results show that the pipeline works. They are not study results.

Restart it at any time: finished checkers are skipped.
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

HOME, HERE = Path.home(), Path(__file__).resolve().parent
MODELS = {
    "qwen3": "Qwen/Qwen3-30B-A3B-Thinking-2507",
    "gemma4": "google/gemma-4-26B-A4B-it",
    "gptoss": "openai/gpt-oss-20b",
}
SEED = 42
FACTS = ["vasopressor", "renal_replacement", "rbc_transfusion"]
QUESTIONS = {   # verbatim from the Paper 24 delegate (P8 v2)
    "vasopressor": "Did the patient receive any intravenous norepinephrine, "
                   "epinephrine, phenylephrine, vasopressin or dopamine?",
    "renal_replacement": "Did the patient receive renal replacement therapy "
                         "(haemodialysis, CRRT, CVVH, CVVHD, CVVHDF, SCUF or "
                         "peritoneal dialysis)?",
    "rbc_transfusion": "Did the patient receive a transfusion of red blood cells "
                       "(packed red blood cells)?",
}
SYSTEM = ("You check the work of a clinical chart abstractor. You judge strictly "
          "from the document provided.")
FIXED_DATE = "2026-12-23"      # the gpt-oss template inserts today's date
LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.0}
TARGETS = r"^(?!.*(vision|audio)).*self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
LR, ACCUM, CLIP = 1e-4, 8, 1.0
N_VAL, N_COHORT, N_TRAIN_FULL = 300, 4078, 2700


def log(m: str = "") -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {m}" if m else "", flush=True)


# --------------------------------------------------------------------- prompt
def user_prompt(text: str, answers: dict) -> str:
    qs = "\n".join(f"{i}. {f}: {QUESTIONS[f]}\n   Abstractor's answer: {answers[f]}"
                   for i, f in enumerate(FACTS, 1))
    return ("DISCHARGE SUMMARY\n<<<\n" + text + "\n>>>\n\n"
            "An abstractor read the discharge summary above and answered three "
            "questions about THIS hospital admission:\n\n" + qs + "\n\n"
            "Check each answer against the summary. \"yes\" is the correct answer if "
            "the summary states or clearly implies that it happened during this "
            "admission; otherwise \"no\" is the correct answer. A statement that the "
            "patient received \"pressors\" or \"vasopressors\" counts as vasopressor "
            "use, even if no drug is named.\n\n"
            "Reply with exactly three lines and nothing else:\n"
            + "\n".join(f"{f}: right or wrong" for f in FACTS))


def render(tok, family: str, text: str, answers: dict) -> str:
    """Chat prompt up to the point where the direct answer starts."""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt(text, answers)}]
    kw = {"tokenize": False, "add_generation_prompt": True}
    if family == "gptoss":
        s = tok.apply_chat_template(msgs, reasoning_effort="low", **kw)
        head, sep, rest = s.partition("<|end|>")
        head, n = re.subn(r"(Current date: )\d{4}-\d{2}-\d{2}",
                          r"\g<1>" + FIXED_DATE, head)
        if n != 1:
            raise RuntimeError("gpt-oss template: date line not found")
        s = head + sep + rest
        tail, add = "<|start|>assistant", "<|channel|>final<|message|>"
    elif family == "gemma4":
        s = tok.apply_chat_template(msgs, enable_thinking=False, **kw)
        tail, add = "<|turn>model\n<|channel>thought\n<channel|>", ""
    else:
        s = tok.apply_chat_template(msgs, **kw)
        tail, add = "<|im_start|>assistant\n<think>\n", "\n</think>\n\n"
    if not s.endswith(tail):
        raise RuntimeError(f"{family}: unexpected end of chat template: {s[-60:]!r}")
    return s + add


class Codec:
    """Token ids of the reply. Pieces are encoded separately, so training and
    scoring always see the same ids."""

    def __init__(self, tok, family: str):
        self.tok, self.family = tok, family
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        self.lead = [enc(("" if i == 0 else "\n") + f + ":") for i, f in enumerate(FACTS)]
        r, w = enc(" right"), enc(" wrong")
        if len(r) != 1 or len(w) != 1:
            raise RuntimeError(f"{family}: verdict words are not single tokens {r} {w}")
        self.right, self.wrong = r[0], w[0]

    def prompt_ids(self, rec: dict) -> list[int]:
        return self.tok(render(self.tok, self.family, rec["text"], rec["answers"]),
                        add_special_tokens=False)["input_ids"]


# ----------------------------------------------------------------------- data
def load_data(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        recs = [json.loads(x) for x in fh]
    want = json.loads((HERE / "locked_lists.json").read_text())["training_set"][
        "sha256_note_ids_in_draw_order"]
    got = hashlib.sha256(("\n".join(r["note_id"] for r in recs) + "\n").encode()).hexdigest()
    if got != want:
        sys.exit("[fatal] the data file is not the locked training list")
    return recs


def split(recs: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    idx = list(range(len(recs)))
    random.Random(seed).shuffle(idx)
    return [recs[i] for i in idx[N_VAL:]], [recs[i] for i in idx[:N_VAL]]


# ------------------------------------------------- gpt-oss attention, fast form
def fast_gptoss_attention() -> None:
    """transformers offers only the slow 'eager' attention for gpt-oss, because
    each head has a learned "sink" logit s that joins the softmax with value 0.
    The same formula fits PyTorch's fused attention if the sink is written as an
    extra key: queries get one extra coordinate 1, ordinary keys get 0 there, and
    the sink key is zero except for s/scaling in that coordinate, so that
    query . sink_key * scaling = s. Exact up to rounding."""
    import torch
    import torch.nn.functional as F
    from transformers.models.gpt_oss import modeling_gpt_oss as g

    def forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        k = g.repeat_kv(key, module.num_key_value_groups)
        v = g.repeat_kv(value, module.num_key_value_groups)
        b, h, n, d = k.shape
        pad = 8                                  # keeps the width a multiple of 8
        q = F.pad(query, (0, pad))
        q[..., d] = 1.0
        k = F.pad(k, (0, pad, 0, 1))             # last row: the sink key
        k[:, :, n, d] = (module.sinks / scaling).to(k.dtype).expand(b, h)
        v = F.pad(v, (0, 0, 0, 1))               # the sink's value is zero
        m = None if attention_mask is None else F.pad(attention_mask.to(q.dtype), (0, 1))
        if m is None and q.shape[2] > 1:
            raise RuntimeError("gpt-oss attention: mask expected")
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=scaling)
        return out.transpose(1, 2).contiguous(), None

    g.eager_attention_forward = forward


# ------------------------------------------------------------- score and train
def score(model, codec: Codec, recs: list[dict], every: int = 25) -> list[dict]:
    """Greedy reply, restricted to 'right' or 'wrong' at each verdict."""
    import torch
    model.eval()
    dev, out, t0 = next(model.parameters()).device, [], time.time()
    with torch.inference_mode():
        for i, rec in enumerate(recs, 1):
            step, past, seen, res = codec.prompt_ids(rec), None, 0, {}
            n = len(step)
            for f, lead in zip(FACTS, codec.lead):
                step = step + lead
                seen += len(step)
                o = model(input_ids=torch.tensor([step], device=dev),
                          attention_mask=torch.ones(1, seen, dtype=torch.long, device=dev),
                          cache=past, use_cache=True, logits_to_keep=1)
                past, lg = o.past_key_values, o.logits[0, -1].float()
                m = float(lg[codec.wrong] - lg[codec.right])
                if not math.isfinite(m):
                    raise RuntimeError("non-finite score")
                res[f] = m
                step = [codec.wrong if m > 0 else codec.right]
            out.append({"note_id": rec["note_id"], "margin": res, "tokens": n})
            if i % every == 0:
                log(f"      scored {i}/{len(recs)}, {(time.time()-t0)/i:.1f} s/note")
    return out


def tally(recs: list[dict], sc: list[dict]) -> dict:
    c = {"misses": 0, "caught": 0, "correct": 0, "flagged": 0}
    for r, s in zip(recs, sc):
        flag, lab = s["margin"]["vasopressor"] > 0, r["labels"]["vasopressor"]
        if lab == "wrong":
            c["misses"] += 1
            c["caught"] += flag
        elif lab == "right":
            c["correct"] += 1
            c["flagged"] += flag
    return c


def train(model, codec: Codec, recs: list[dict], seed: int) -> dict:
    import torch
    import torch.nn.functional as F
    model.train()
    dev = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    n_up, warm = math.ceil(len(recs) / ACCUM), 5
    order = list(range(len(recs)))
    random.Random(seed).shuffle(order)
    t0, toks, losses, buf, longest = time.time(), 0, [], [], 0
    for k, j in enumerate(order, 1):
        rec = recs[j]
        ids, pos, gold = codec.prompt_ids(rec), [], []
        for f, lead in zip(FACTS, codec.lead):
            ids = ids + lead
            lab = rec["labels"][f]
            if lab != "excluded":
                pos.append(len(ids) - 1)
                gold.append(codec.wrong if lab == "wrong" else codec.right)
            ids = ids + [codec.wrong if lab == "wrong" else codec.right]
        toks, longest = toks + len(ids), max(longest, len(ids))
        if pos:
            o = model(input_ids=torch.tensor([ids], device=dev),
                      attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=dev),
                      use_cache=False, logits_to_keep=torch.tensor(pos, device=dev))
            loss = F.cross_entropy(o.logits[0].float(), torch.tensor(gold, device=dev))
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            (loss / ACCUM).backward()
            buf.append(loss.item())
        if k % ACCUM == 0 or k == len(order):
            up = math.ceil(k / ACCUM)
            for g in opt.param_groups:
                g["lr"] = LR * min(1.0, up / warm)
            gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
            if not math.isfinite(gn):
                raise RuntimeError("non-finite gradient")
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(sum(buf) / max(1, len(buf)))
            buf = []
            if up % 5 == 0 or up == n_up:
                s = time.time() - t0
                log(f"      update {up}/{n_up}  loss {losses[-1]:.3f}  "
                    f"grad {gn:.2f}  {toks/s:.0f} tokens/s")
    s = time.time() - t0
    return {"seconds": s, "tokens": toks, "tokens_per_s": toks / s, "notes": len(recs),
            "longest": longest, "loss": losses}


# ------------------------------------------------------------------ one checker
def snapshot(repo: str, offline: bool) -> tuple[str, str]:
    if Path(repo).is_dir():
        return repo, "local"
    from huggingface_hub import snapshot_download
    p = snapshot_download(repo, local_files_only=offline,
                          ignore_patterns=["original/*", "metal/*", "*.bin", ".eval_results/*"])
    return p, Path(p).name


def run_one(family: str, a) -> None:
    import peft
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    path, commit = snapshot(a.models[family], offline=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not a.allow_cpu:
        sys.exit("[fatal] no GPU visible to torch")
    if dev == "cuda":       # shared memory: stop with an error, do not freeze
        torch.cuda.set_per_process_memory_fraction(0.92)
    if family == "gptoss":
        fast_gptoss_attention()
    recs = load_data(a.data)
    tr, va = split(recs, SEED)
    va, tr = va[:a.n_score], tr[:a.n_train]
    tok = AutoTokenizer.from_pretrained(path)
    codec = Codec(tok, family)

    cfg = AutoConfig.from_pretrained(path)
    cls = (transformers.AutoModelForMultimodalLM if family == "gemma4"
           else transformers.AutoModelForCausalLM)
    kw = {"dtype": torch.bfloat16, "device_map": {"": dev}}
    if getattr(cfg, "quantization_config", None):       # gpt-oss: MXFP4 -> bf16
        kw["quantization_config"] = transformers.Mxfp4Config(dequantize=True)
    t0 = time.time()
    torch.manual_seed(SEED)
    model = cls.from_pretrained(path, **kw)
    r = {"family": family, "repo": a.models[family], "commit": commit,
         "load_s": time.time() - t0,
         "dtype": str(next(model.parameters()).dtype),
         "attention": "fused, with sink key" if family == "gptoss"
                      else model.config._attn_implementation}
    log(f"   loaded in {r['load_s']/60:.1f} min")

    log(f"   untrained: {len(va)} validation notes")
    t0 = time.time()
    s0 = score(model, codec, va)
    r["score_s_per_note"] = (time.time() - t0) / len(va)
    r["median_tokens"] = sorted(x["tokens"] for x in s0)[len(s0) // 2]
    r["untrained"] = tally(va, s0)

    log(f"   fine-tuning: {len(tr)} training notes")
    model.config.use_cache = False
    model = peft.get_peft_model(model, peft.LoraConfig(target_modules=TARGETS, bias="none",
                                                       task_type="CAUSAL_LM", **LORA))
    r["adapted_layers"] = sum(n.endswith("lora_A.default") for n, _ in model.named_modules())
    r["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    r["train"] = train(model, codec, tr, SEED)
    model.gradient_checkpointing_disable()
    adir = a.out / f"adapter_{family}"
    model.save_pretrained(adir)

    log("   after the short fine-tune: the same notes")
    s1 = score(model, codec, va)
    r["tuned"] = tally(va, s1)
    r["mean_change"] = sum(abs(x["margin"]["vasopressor"] - y["margin"]["vasopressor"])
                           for x, y in zip(s0, s1)) / len(va)
    r["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else None
    r["software"] = {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__,
                     "host": platform.node(), "device": dev}
    (a.out / f"result_{family}.json").write_text(json.dumps(r, indent=2) + "\n")
    log(f"   {family} finished")


# --------------------------------------------------------------------- summary
def summary(a) -> None:
    lines, infer, epoch, bad = ["", "=" * 74, "PAPER 30 STEP 3 SUMMARY (training-set notes only)", ""], 0.0, 0.0, []
    pc = lambda k, n: f"{k}/{n}"
    for fam in a.models:
        f = a.out / f"result_{fam}.json"
        if not f.exists():
            bad.append(fam)
            lines += [f"{fam}: FAILED, see {a.out / (fam + '.log')}", ""]
            continue
        r = json.loads(f.read_text())
        t, u, v = r["train"], r["untrained"], r["tuned"]
        i_h = r["score_s_per_note"] * N_COHORT / 3600
        e_h = t["seconds"] / t["notes"] * N_TRAIN_FULL / 3600
        infer, epoch = infer + i_h, epoch + e_h
        lines += [
            f"{fam}  commit {r['commit'][:12]}  {r['dtype']}  {r['attention']}  "
            f"adapted layers {r['adapted_layers']}",
            f"   load {r['load_s']/60:.1f} min   peak memory "
            + (f"{r['peak_gb']:.1f} GB" if r["peak_gb"] else "n/a")
            + f"   median prompt {r['median_tokens']} tokens   longest {t['longest']}",
            f"   scoring {r['score_s_per_note']:.2f} s/note  -> {i_h:.1f} h for 4,078 notes",
            f"   training {t['tokens_per_s']:.0f} tokens/s -> {e_h:.1f} h per pass of 2,700 notes",
            f"   loss first 5 updates {sum(t['loss'][:5])/len(t['loss'][:5]):.3f}, "
            f"last 5 {sum(t['loss'][-5:])/len(t['loss'][-5:]):.3f}",
            f"   untrained:   caught {pc(u['caught'], u['misses'])}, "
            f"false flags {pc(u['flagged'], u['correct'])}",
            f"   short tune:  caught {pc(v['caught'], v['misses'])}, "
            f"false flags {pc(v['flagged'], v['correct'])}", ""]
    if not bad:
        lines += ["PROJECTED PILOT TIME",
                  f"   three untrained arms                {infer:.1f} h"]
        lines += [f"   fine-tuning, {p} pass{'es' if p > 1 else '  '} + three trained arms "
                  f"{epoch * p + infer:.1f} h" for p in (1, 2, 3)]
        lines += ["", "ALL TESTED CHECKERS WORK"]
    else:
        lines += [f"NOT COMPLETE: {', '.join(bad)}. Send this output and the log file."]
    lines += ["=" * 74]
    (a.out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HOME / "paper30" / "paper30_training.jsonl.gz")
    ap.add_argument("--out", type=Path, default=HOME / "paper30" / "step3")
    ap.add_argument("--one", choices=list(MODELS))
    ap.add_argument("--only", nargs="+", choices=list(MODELS))
    ap.add_argument("--n-score", type=int, default=100)
    ap.add_argument("--n-train", type=int, default=160)
    ap.add_argument("--models-json", help="testing only")
    ap.add_argument("--allow-cpu", action="store_true", help="testing only")
    a = ap.parse_args()
    a.models = json.loads(a.models_json) if a.models_json else MODELS
    if a.only:
        a.models = {f: a.models[f] for f in a.only}
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.data.exists():
        sys.exit(f"[fatal] data file not found: {a.data}")
    if a.one:
        try:
            run_one(a.one, a)
        except Exception:                       # noqa: BLE001
            tb = traceback.format_exc()         # code locations only, no note text
            print(tb, flush=True)
            sys.exit(1)
        return
    n = len(load_data(a.data))
    log(f"data: {n} notes, hash matches the locked training list")
    for fam, repo in a.models.items():
        if not (a.out / f"result_{fam}.json").exists():
            log(f"download {repo} (skipped if already on this machine)")
            snapshot(repo, offline=False)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    for fam in a.models:
        if (a.out / f"result_{fam}.json").exists():
            log(f"{fam}: finished earlier, skipped")
            continue
        log(f"{fam}: start")
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--one", fam]
        with (a.out / f"{fam}.log").open("w") as fh:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, env=env)
            for ln in p.stdout:
                fh.write(ln)
                fh.flush()
                if ln.startswith("["):
                    print(ln, end="", flush=True)
            if p.wait():
                log(f"{fam}: FAILED (exit {p.returncode}); continuing with the next")
    summary(a)


if __name__ == "__main__":
    main()
