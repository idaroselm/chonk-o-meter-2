#!/usr/bin/env python3
"""Chonk-O-meter labeling tool: a small local web app for scoring cat photos on the 9-point
Body Condition Score (BCS). Standard library only.

Run from the chonk-o-meter-2 folder (after label_tool/prepare_photos.py):
    python3 label_tool/label_app.py                # label; opens http://127.0.0.1:8765
    python3 label_tool/label_app.py --relabel 50   # consistency check: re-score 50 random photos blind

Every save is written to disk immediately, so you can stop (Ctrl+C) and resume any time.
Outputs: data/labels.csv (main) and data/labels_relabel.csv (re-label check).
"""
import argparse
import csv
import json
import mimetypes
import os
import random
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["image_id", "bcs", "unscorable", "view", "coat", "note", "labeled_at"]
VIEWS = {"side", "top", "lying", "front"}
COATS = {"short", "long", "hairless"}


def read_csv(path):
    if not Path(path).exists():
        return {}
    with open(path, newline="") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


class Store:
    def __init__(self, manifest, labels_path, relabel_n, seed):
        self.lock = threading.RLock()
        with open(manifest, newline="") as f:
            rows = list(csv.DictReader(f))
        self.meta = {r["image_id"]: r for r in rows}
        if relabel_n:
            self.mode = "relabel"
            primary = read_csv(labels_path)
            ids_file = ROOT / "data" / "relabel_ids.txt"
            if ids_file.exists():
                self.queue = ids_file.read_text().split()
            else:
                pool = sorted(i for i, r in primary.items() if r.get("unscorable") != "1" and r.get("bcs"))
                if len(pool) < relabel_n:
                    print(f"Only {len(pool)} scored photos so far; re-labeling all of them.")
                self.queue = random.Random(seed).sample(pool, min(relabel_n, len(pool)))
                ids_file.write_text("\n".join(self.queue) + "\n")
            self.out = ROOT / "data" / "labels_relabel.csv"
        else:
            self.mode = "label"
            self.queue = [r["image_id"] for r in sorted(rows, key=lambda r: r["order"]) if r["sampled"] == "1"]
            self.out = Path(labels_path)
        self.labels = read_csv(self.out)
        self.history = []

    def item(self, iid, msg=""):
        m = self.meta[iid]
        return {"id": iid, "url": f"/img/{iid}", "coat_default": m.get("coat_default", ""),
                "label": self.labels.get(iid), "done": self.done(), "total": len(self.queue),
                "mode": self.mode, "msg": msg}

    def done(self):
        return sum(1 for i in self.queue if i in self.labels)

    def next_item(self, msg=""):
        with self.lock:
            for iid in self.queue:
                if iid not in self.labels:
                    return self.item(iid, msg)
            return {"finished": True, "done": self.done(), "total": len(self.queue), "mode": self.mode}

    def save(self, b):
        iid = b.get("id")
        if iid not in self.meta:
            raise ValueError("Unknown image id.")
        uns = bool(b.get("unscorable"))
        bcs = ""
        if not uns:
            try:
                bcs = int(b.get("bcs"))
            except (TypeError, ValueError):
                raise ValueError("Score must be 1 to 9.")
            if not 1 <= bcs <= 9:
                raise ValueError("Score must be 1 to 9.")
        view = b.get("view") or ""
        coat = b.get("coat") or ""
        if view and view not in VIEWS:
            raise ValueError("Unknown view.")
        if coat and coat not in COATS:
            raise ValueError("Unknown coat.")
        if not uns and (not view or not coat):
            raise ValueError("Pick a view and a coat before scoring.")
        note = " ".join(str(b.get("note", "")).split())[:300]
        with self.lock:
            self.labels[iid] = {"image_id": iid, "bcs": str(bcs), "unscorable": "1" if uns else "0",
                                "view": view, "coat": coat, "note": note,
                                "labeled_at": datetime.now().isoformat(timespec="seconds")}
            self.write()
            self.history.append(iid)
            return self.next_item()

    def back(self):
        with self.lock:
            if not self.history:
                return self.next_item("Nothing earlier in this session to go back to.")
            return self.item(self.history.pop(), "Going back: re-saving overwrites the earlier label.")

    def write(self):
        tmp = self.out.with_name(self.out.name + ".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(self.labels.values())
        os.replace(tmp, self.out)

    def image_path(self, iid):
        m = self.meta.get(iid)
        if not m:
            return None
        p = (ROOT / m["relpath"]).resolve()
        return p if ROOT.resolve() in p.parents and p.is_file() else None


class Handler(BaseHTTPRequestHandler):
    store = None

    def log_message(self, *args):
        pass

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if ctype.startswith("application/json") else "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def json(self, obj, code=200):
        self.send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif path == "/api/next":
            self.json(self.store.next_item())
        elif path.startswith("/img/"):
            p = self.store.image_path(unquote(path[5:]))
            if p is None:
                self.send(404, b"not found", "text/plain")
            else:
                self.send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")
        else:
            self.send(404, b"not found", "text/plain")

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self.json({"error": "Bad request."}, 400)
        if path == "/api/label":
            try:
                self.json(self.store.save(body))
            except ValueError as e:
                self.json({"error": str(e)}, 400)
        elif path == "/api/back":
            self.json(self.store.back())
        else:
            self.send(404, b"not found", "text/plain")


PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Chonk-O-meter labeling</title>
<style>
:root{--bg:#f7f5f2;--ink:#222;--muted:#666;--line:#ddd;--acc:#c2410c}
*{box-sizing:border-box}
body{margin:0;font:15px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:var(--bg);color:var(--ink);display:flex;height:100vh}
#left{flex:1;display:flex;align-items:center;justify-content:center;padding:16px;min-width:0}
#left img{max-width:100%;max-height:calc(100vh - 32px);object-fit:contain;border-radius:8px;box-shadow:0 1px 4px #0002}
#right{width:390px;border-left:1px solid var(--line);padding:16px;overflow-y:auto;background:#fff}
h1{font-size:17px;margin:0 0 4px}.muted{color:var(--muted);font-size:13px;font-weight:400}
.bar{height:6px;background:#eee;border-radius:3px;margin:8px 0 14px}.bar div{height:100%;width:0;background:var(--acc);border-radius:3px}
.group{margin-bottom:12px}.group h2{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);margin:0 0 6px}
.opts{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
button{font:inherit;border:1px solid var(--line);background:#fff;border-radius:6px;padding:5px 9px;cursor:pointer;color:var(--ink)}
button:hover{border-color:#bbb}button.on{border-color:var(--acc);background:#fff3ec;font-weight:600}
.score{display:grid;grid-template-columns:24px 1fr;gap:8px;align-items:center;width:100%;text-align:left;padding:4px 8px;margin-bottom:3px}
.score b{font-size:16px;text-align:center}.score span{font-size:12px;line-height:1.3;color:#444}
.band{font-size:11px;color:var(--muted);margin:6px 0 2px;text-transform:uppercase;letter-spacing:.05em}
input[type=text]{width:100%;padding:6px 8px;border:1px solid var(--line);border-radius:6px;font:inherit}
#msg{min-height:20px;color:var(--acc);font-weight:600;margin:-6px 0 8px;font-size:13.5px}
kbd{font:11px ui-monospace,monospace;border:1px solid #ccc;border-radius:3px;padding:0 4px;background:#f6f6f6}
p.help{font-size:12.5px;color:var(--muted)}
</style></head><body>
<div id="left"><img id="img" alt="Cat photo to score"></div>
<div id="right">
<h1>Chonk-O-meter labeling <span id="mode" class="muted"></span></h1>
<div class="muted"><span id="count"></span> &middot; <span id="imgid"></span></div>
<div class="bar"><div id="fill"></div></div>
<div id="msg"></div>
<div class="group"><h2>1. View (required)</h2><div class="opts" id="views"></div></div>
<div class="group"><h2>2. Coat</h2><div class="opts" id="coats"></div></div>
<div class="group"><h2>3. Body condition score (saves and moves on)</h2><div id="scores"></div>
<button id="unscorable" style="width:100%;margin-top:6px"><kbd>U</kbd> Unscorable: body hidden, face only, or no cat</button></div>
<div class="group"><h2>Note (optional, <kbd>N</kbd>)</h2><input id="note" type="text" placeholder="e.g. belly hidden by blanket"></div>
<button id="back"><kbd>B</kbd> Back</button>
<p class="help">Pick a view, check the coat, then press 1 to 9. Judge waist, belly and overall shape, not fur volume. The photo name is hidden on purpose so the breed doesn't sway your score.</p>
</div>
<script>
const $=id=>document.getElementById(id);
const VIEWS=[["side","S","Side"],["top","T","Top-down"],["lying","L","Lying / curled"],["front","F","Front / face-on"]];
const COATS=[["short","Short"],["long","Long"],["hairless","Hairless"]];
const CUES={1:"Emaciated. Ribs, spine and hip bones visible from a distance; severe tuck; no fat.",
2:"Very thin. Ribs easily visible on short coats; spine obvious; pronounced tuck.",
3:"Thin. Bony outline still clear; obvious waist; almost no belly fat.",
4:"Lean. Clear waist behind the ribs; slight tuck; little belly fat.",
5:"Ideal. Well proportioned; waist visible but not pronounced; small belly pad.",
6:"Slightly heavy. Waist and belly pad noticeable; no tuck.",
7:"Heavy. Waist hard to see; rounded belly; moderate belly pad.",
8:"Obese. No waist; obviously round belly; fat over the lower back.",
9:"Severely obese. Heavy fat on back, face and legs; belly distended."};
const BANDS={1:"Under ideal",4:"Ideal range",6:"Over ideal"};
let cur=null,view=null,coat=null,busy=false;
function build(){
 $("views").innerHTML=VIEWS.map(([v,k,l])=>`<button data-v="${v}"><kbd>${k}</kbd> ${l}</button>`).join("");
 $("coats").innerHTML=COATS.map(([c,l])=>`<button data-c="${c}">${l}</button>`).join("")+` <span class="muted"><kbd>H</kbd> cycles</span>`;
 let h="";for(let s=1;s<=9;s++){if(BANDS[s])h+=`<div class="band">${BANDS[s]}</div>`;h+=`<button class="score" data-s="${s}"><b>${s}</b><span>${CUES[s]}</span></button>`;}
 $("scores").innerHTML=h;
 $("views").onclick=e=>{const b=e.target.closest("button");if(b){view=b.dataset.v;paint();}};
 $("coats").onclick=e=>{const b=e.target.closest("button");if(b){coat=b.dataset.c;paint();}};
 $("scores").onclick=e=>{const b=e.target.closest("button");if(b)save(+b.dataset.s,false);};
 $("unscorable").onclick=()=>save(null,true);
 $("back").onclick=back;
}
function paint(){
 const l=cur&&cur.label;
 document.querySelectorAll("#views button").forEach(b=>b.classList.toggle("on",b.dataset.v===view));
 document.querySelectorAll("#coats button").forEach(b=>b.classList.toggle("on",b.dataset.c===coat));
 document.querySelectorAll("#scores button").forEach(b=>b.classList.toggle("on",!!l&&l.bcs===b.dataset.s));
 $("unscorable").classList.toggle("on",!!l&&l.unscorable==="1");
}
function msg(t){$("msg").textContent=t||"";}
function render(it){
 if(it.error){msg(it.error);return;}
 $("mode").textContent=it.mode==="relabel"?"· re-label check":"";
 $("count").textContent=`${it.done} / ${it.total} labeled`;
 $("fill").style.width=(it.total?100*it.done/it.total:0)+"%";
 if(it.finished){cur=null;$("img").removeAttribute("src");$("imgid").textContent="";msg("All done. Every label is saved.");paint();return;}
 cur=it;$("img").src=it.url;$("imgid").textContent=it.id;
 const l=it.label;view=l?(l.view||null):null;coat=(l&&l.coat)||it.coat_default||null;$("note").value=l?(l.note||""):"";
 msg(it.msg||"");paint();
}
async function call(url,body){
 busy=true;
 try{const r=await fetch(url,{method:body?"POST":"GET",headers:{"Content-Type":"application/json"},body:body?JSON.stringify(body):undefined});render(await r.json());}
 catch(e){msg("Can't reach the labeling server. Is it still running in Terminal?");}
 finally{busy=false;}
}
function save(s,uns){
 if(!cur||busy)return;
 if(!uns&&!view){msg("Pick a view first: S, T, L or F.");return;}
 if(!uns&&!coat){msg("Pick a coat first: H cycles through them.");return;}
 call("/api/label",{id:cur.id,bcs:s,unscorable:uns,view:view||"",coat:coat||"",note:$("note").value});
}
function back(){if(!busy)call("/api/back",{});}
document.addEventListener("keydown",e=>{
 if(e.target===$("note")){if(e.key==="Enter"||e.key==="Escape")$("note").blur();return;}
 if(e.metaKey||e.ctrlKey||e.altKey)return;
 const k=e.key.toLowerCase();
 if(/^[1-9]$/.test(k))save(+k,false);
 else if(k==="u")save(null,true);
 else if(k==="h"){const i=COATS.findIndex(c=>c[0]===coat);coat=COATS[(i+1)%COATS.length][0];paint();}
 else if(k==="b"||k==="backspace"){e.preventDefault();back();}
 else if(k==="n"){e.preventDefault();$("note").focus();}
 else{const v=VIEWS.find(x=>x[1].toLowerCase()===k);if(v){view=v[0];paint();}}
});
build();call("/api/next");
</script></body></html>'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "manifest.csv"))
    ap.add_argument("--labels", default=str(ROOT / "data" / "labels.csv"))
    ap.add_argument("--relabel", type=int, default=0, help="re-label N random scored photos blind (consistency check)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    if not Path(args.manifest).exists():
        raise SystemExit("No manifest yet: run python3 label_tool/prepare_photos.py first.")
    Handler.store = Store(args.manifest, args.labels, args.relabel, args.seed)
    s = Handler.store
    url = f"http://127.0.0.1:{args.port}"
    print(f"{'Re-label check' if s.mode == 'relabel' else 'Labeling'}: {s.done()} / {len(s.queue)} done. Saving to {s.out.relative_to(ROOT)}")
    print(f"Open {url}  (Ctrl+C to stop; progress is saved after every photo)", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Labels are saved.")


if __name__ == "__main__":
    main()
