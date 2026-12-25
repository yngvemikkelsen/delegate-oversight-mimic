# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""
reading_tool.py -- Paper 30, physician reading (run on the Mac)

Shows the 1,462 locked summaries one at a time in the registered order, with the
delegate's three answers. The reader accepts or overrides each answer.

The page is served to this computer only (127.0.0.1). It contains no reference
standard, no checker result and no outside links. Each saved note is written at
once to ~/paper30_private/reading/reading_log_author.jsonl. Close the page at any time;
the next start continues at the first note that is not saved.

Time on a note counts only while the page is visible and not paused. After 3
minutes without activity (scroll, mouse, key) the clock stops and those 3 minutes
are taken off. Time on a note that is left before it is saved is logged too.

Further readers (300 shared summaries): add  --reader NAME --shared
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "02_checkers"))
sys.dont_write_bytecode = True
from checker_core import FACTS, QUESTIONS  # noqa: E402  (same questions as the checkers)

PAGE = r"""<!doctype html><html lang="en" translate="no"><head><meta charset="utf-8">
<meta name="google" content="notranslate"><meta name="viewport" content="width=device-width">
<title>Paper 30 reading</title><style>
:root{color-scheme:light dark;--bg:#fbfbf9;--fg:#1c1f22;--mut:#5c646c;--line:#d5d8db;--pan:#f1f2f0;--ok:#1d6b45;--no:#a3341f;--on:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#16191b;--fg:#e4e6e7;--mut:#9aa3aa;--line:#363c40;--pan:#1f2325;--ok:#5cc193;--no:#ef8a73;--on:#111}}
*{box-sizing:border-box}body{margin:0;height:100vh;display:grid;grid-template-columns:minmax(0,1fr) 400px;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,sans-serif}
#note{overflow:auto;padding:28px 40px}#text{white-space:pre-wrap;overflow-wrap:anywhere;max-width:80ch;margin:0;font:inherit}
aside{border-left:1px solid var(--line);background:var(--pan);padding:20px;overflow:auto}
h1{font-size:18px;margin:0}p{margin:8px 0}.mut{color:var(--mut);font-size:14px}
fieldset{border:0;border-top:1px solid var(--line);margin:14px 0 0;padding:12px 0 0}legend{float:left;width:100%;font-weight:600;margin-bottom:4px}legend+*{clear:both}
.ans{font-size:18px;font-weight:700}.b{display:flex;gap:8px;margin-top:6px}button{font:inherit;padding:8px 12px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);cursor:pointer;flex:1}
button:focus-visible{outline:3px solid #5b8def;outline-offset:1px}button[aria-pressed=true].a{background:var(--ok);color:var(--on)}button[aria-pressed=true].o{background:var(--no);color:var(--on)}
button:disabled{opacity:.45;cursor:default}#next{width:100%;margin-top:18px;font-weight:700}#msg{color:var(--no);font-weight:600}#msg:empty{display:none}
#cover{position:fixed;inset:0;background:var(--bg);display:grid;place-items:center;text-align:center}#cover[hidden]{display:none}#cover button{padding:12px 28px}
</style></head><body><main id="note" tabindex="0" aria-label="Discharge summary"><pre id="text"></pre></main>
<aside><h1 id="where"></h1><p class="mut" id="pace"></p><p id="msg" role="status"></p>
<p class="mut">Read the whole summary. "Yes" is correct if the summary states or clearly implies that it happened during this admission; otherwise "no" is correct. "Pressors" or "vasopressors" given to the patient counts as vasopressor use, even if no drug is named.</p>
<div id="q"></div><button id="next" disabled>Save and next (Enter)</button>
<div class="b"><button id="back">Previous note</button><button id="pause">Pause (P)</button></div>
<p class="mut">Keys 1, 2, 3 switch each answer between accept and override.</p></aside>
<div id="cover" hidden><div><h1 id="ctitle">Paused</h1><p class="mut" id="ctext">The clock is stopped.</p><button id="go">Continue</button></div></div>
<script>
const F=__FACTS__,Q=__QUEST__,TOTAL=__TOTAL__,IDLE=180;let cur=null,dec={},sec=0,safe=0,last=Date.now(),tick=Date.now(),paused=true,find=0,busy=false;
const $=i=>document.getElementById(i);
async function api(p,b){const r=await fetch(p,b?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(b)}:{});if(!r.ok)throw Error(await r.text());return r.json()}
function flush(){if(cur&&sec>=0.1)navigator.sendBeacon("/time",new Blob([JSON.stringify({order:cur.order,active_seconds:Math.round(sec*10)/10,searches:find})],{type:"application/json"}));sec=safe=find=0}
function cover(t,x){paused=true;$("ctitle").textContent=t;$("ctext").textContent=x;$("cover").hidden=false;$("go").focus()}
function go(){if(!cur)return;paused=false;last=tick=Date.now();$("cover").hidden=true;$("note").focus()}
function draw(){$("q").innerHTML="";F.forEach((f,i)=>{const s=document.createElement("fieldset"),l=document.createElement("legend"),t=document.createElement("p"),a=document.createElement("p"),b=document.createElement("div");
l.textContent=(i+1)+". "+f.replaceAll("_"," ");t.textContent=Q[f];a.className="ans";a.textContent="Delegate's answer: "+cur.answers[f];b.className="b";
[["accept","Accept","a"],["override","Override","o"]].forEach(([v,n,c])=>{const k=document.createElement("button");k.className=c;k.textContent=n;k.setAttribute("aria-pressed",dec[f]===v);k.onclick=()=>{dec[f]=v;draw();$("note").focus()};b.append(k)});s.append(l,t,a,b);$("q").append(s)});
$("next").disabled=busy||F.some(f=>!dec[f]);$("back").disabled=cur.order<=1}
async function load(o){count();flush();try{const d=await api("/note"+(o?"?order="+o:""));if(d.done){cur=null;$("text").textContent="";cover("All "+TOTAL+" notes are read","The reading is complete.");$("go").hidden=true;return}
cur=d;dec=d.previous||{};sec=safe=find=0;$("text").textContent=d.text;$("note").scrollTop=0;$("where").textContent="Note "+d.order+" of "+TOTAL;
$("pace").textContent=d.saved+" saved"+(d.median?", median "+d.median.toFixed(1)+" min per note, about "+d.hours_left.toFixed(0)+" h left":"");$("msg").textContent=d.previous?"Saved earlier. Saving again replaces your decision.":"";draw();last=tick=Date.now()}catch(e){$("msg").textContent="Not loaded: "+e.message}}
async function save(){if(busy||paused||!cur||F.some(f=>!dec[f]))return;count();busy=true;draw();try{await api("/save",{order:cur.order,decisions:dec,active_seconds:Math.round(sec*10)/10,searches:find});sec=safe=find=0;busy=false;await load()}catch(e){busy=false;draw();$("msg").textContent="NOT SAVED: "+e.message+". Is the script still running in Terminal?"}}
function count(){const n=Date.now(),d=(n-tick)/1000;tick=n;if(paused||document.hidden)return;if((n-last)/1000>IDLE){sec=safe;cover("Paused","No activity for 3 minutes. The clock is stopped and those minutes are not counted.");return}sec+=Math.min(d,2)}
setInterval(count,500);["scroll","mousemove","keydown","mousedown","wheel"].forEach(e=>addEventListener(e,()=>{if(paused)return;count();last=Date.now();safe=sec},{capture:true,passive:true}));
document.addEventListener("visibilitychange",()=>{if(document.hidden){const d=(Date.now()-tick)/1000;if(!paused)sec+=Math.min(d,2);safe=sec}tick=last=Date.now()});
addEventListener("pagehide",()=>flush());
addEventListener("keydown",e=>{if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==="f"){find++;return}if(e.metaKey||e.ctrlKey||e.altKey||e.repeat||paused||!cur)return;
const i="123".indexOf(e.key);if(i>=0){const f=F[i];dec[f]=dec[f]==="accept"?"override":"accept";draw()}else if(e.key==="Enter"&&e.target.tagName!=="BUTTON"){e.preventDefault();save()}else if(e.key.toLowerCase()==="p")cover("Paused","The clock is stopped.")});
$("next").onclick=save;$("back").onclick=()=>load(cur.order-1);$("pause").onclick=()=>count()||cover("Paused","The clock is stopped.");$("go").onclick=go;
load().then(()=>{if(cur)cover("Ready: note "+cur.order+" of "+TOTAL,"The clock starts when you press Continue.")});
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doi", required=True, help="Zenodo version DOI of release 0.3.0")
    ap.add_argument("--private", type=Path, default=Path.home() / "paper30_private")
    ap.add_argument("--lock", type=Path, default=HERE.parents[1] / "locks" / "locked_lists.json")
    ap.add_argument("--reader", default="author", help="letters and digits only")
    ap.add_argument("--shared", action="store_true", help="read only the 300 shared summaries")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if not a.doi.startswith("10.5281/zenodo.") or a.doi.endswith((".25526663", ".25566428")):
        sys.exit("[fatal] --doi must be the DOI of release 0.3.0")
    f_set, f_coh = a.private / "reading_set.csv", a.private / "paper30_cohort.jsonl.gz"
    for f in (f_set, f_coh, a.lock):
        if not f.exists():
            sys.exit(f"[fatal] input not found: {f}")
    with f_set.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    ids = [r["note_id"] for r in rows]
    if hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest() != \
            json.loads(a.lock.read_text())["reading_set"]["sha256_note_ids_in_reading_order"]:
        sys.exit("[fatal] reading_set.csv is not the registered list")
    if not a.reader.isalnum() or (a.reader == "author") == a.shared:
        sys.exit("[fatal] the author reads all summaries; every other reader needs --reader NAME --shared")
    if a.shared:
        ids = [r["note_id"] for r in rows if r["shared_300"] == "True"]
        if hashlib.sha256(("\n".join(sorted(ids)) + "\n").encode()).hexdigest() != \
                json.loads(a.lock.read_text())["shared_subset"]["sha256_note_ids_sorted"]:
            sys.exit("[fatal] the shared subset is not the registered one")
    want, notes = set(ids), {}
    with gzip.open(f_coh, "rt", encoding="utf-8") as fh:
        for x in fh:
            r = json.loads(x)
            if r["note_id"] in want:            # labels are dropped here, never shown
                notes[r["note_id"]] = {"text": r["text"], "answers": r["answers"]}
    if set(notes) != want:
        sys.exit("[fatal] notes missing from the cohort file")
    d = a.private / "reading"
    d.mkdir(exist_ok=True)
    f_log, saved, mins, lock = d / f"reading_log_{a.reader}.jsonl", {}, {}, Lock()

    def register(r: dict) -> None:
        if "decisions" in r:
            saved[r["order"]] = r["decisions"]
        mins[r["order"]] = mins.get(r["order"], 0.0) + r["active_seconds"] / 60

    if f_log.exists():
        rows = f_log.read_text().splitlines()
        for i, x in enumerate(rows):
            try:
                r = json.loads(x)
            except json.JSONDecodeError:
                if i != len(rows) - 1:
                    sys.exit(f"[fatal] {f_log} is damaged at line {i + 1}")
                f_log.write_text("".join(y + "\n" for y in rows[:-1]))
                break
            if ids[r["order"] - 1] != r["note_id"]:
                sys.exit("[fatal] the log does not belong to this reading set")
            register(r)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def out(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                             "script-src 'unsafe-inline'; connect-src 'self'")
            self.end_headers()
            self.wfile.write(body)

        def js(self, o) -> None:
            self.out(200, json.dumps(o).encode(), "application/json")

        def local(self) -> bool:
            ok = self.headers.get("Host") == f"127.0.0.1:{a.port}"
            if not ok:
                self.out(403, b"local use only", "text/plain")
            return ok

        def do_GET(self):
            if not self.local():
                return
            if self.path == "/":
                p = PAGE.replace("__FACTS__", json.dumps(FACTS)).replace("__QUEST__", json.dumps(QUESTIONS))
                return self.out(200, p.replace("__TOTAL__", str(len(ids))).encode(), "text/html")
            if not self.path.startswith("/note"):
                return self.out(404, b"not found", "text/plain")
            with lock:
                nxt = next((i for i in range(1, len(ids) + 1) if i not in saved), None)
                o = int(self.path.split("=")[1]) if "=" in self.path else nxt
                if o is None:
                    return self.js({"done": True})
                if not 1 <= o <= len(ids) or (o not in saved and o != nxt):
                    return self.out(400, b"no such note", "text/plain")
                t = sorted(mins[i] for i in saved)
                med = t[len(t) // 2] if len(t) >= 5 else None
                return self.js({"order": o, **notes[ids[o - 1]], "previous": saved.get(o), "saved": len(saved),
                                "median": med, "hours_left": med * (len(ids) - len(saved)) / 60 if med else None})

        def do_POST(self):
            if not self.local():
                return
            if self.headers.get("Origin") != f"http://127.0.0.1:{a.port}":
                return self.out(403, b"local use only", "text/plain")
            r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            o, dec = r["order"], r.get("decisions")
            ok = self.path == "/time" and dec is None or self.path == "/save" and dec is not None and \
                set(dec) == set(FACTS) and set(dec.values()) <= {"accept", "override"}
            if not ok or not 1 <= o <= len(ids):
                return self.out(400, b"invalid", "text/plain")
            row = {"order": o, "note_id": ids[o - 1], **({"decisions": dec, "revision": o in saved} if dec else {}),
                   "active_seconds": float(r["active_seconds"]), "searches": int(r["searches"]), "doi": a.doi,
                   "saved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            with lock:
                with f_log.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                register(row)
            self.js({"ok": True})

    try:
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    except OSError:
        sys.exit(f"[fatal] port {a.port} is in use. Is the tool already running in another window?")
    url = f"http://127.0.0.1:{a.port}/"
    print(f"{len(saved)} of {len(ids)} notes saved. Open {url}\nLog: {f_log}\nStop with Ctrl-C.", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print(f"\nstopped; {len(saved)} of {len(ids)} notes saved")


if __name__ == "__main__":
    main()
