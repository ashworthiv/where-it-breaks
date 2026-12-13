#!/usr/bin/env python3
"""Local player for ear_test_v2: plays clips in order, writes answers.csv as you go, scores at the end.
Never serves the key. Usage: .venv/bin/python fixer/evidence/scripts/ear_test_app.py [--port 8777]"""
import argparse, csv, json, re, subprocess, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DIR = ROOT / "fixer/evidence/ear_test_v2"
ANS = DIR / "answers.csv"
SCORE = ROOT / "fixer/evidence/scripts/score_ear_test_v2.py"

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Ear test</title>
<style>
body{font:18px/1.4 -apple-system,system-ui,sans-serif;background:#111;color:#eee;max-width:720px;margin:40px auto;padding:0 20px}
h1{font-size:22px;margin:0 0 4px} .sub{color:#999;margin-bottom:24px}
.q{font-size:20px;margin:20px 0 10px} button{font:inherit;padding:12px 22px;margin:4px;border-radius:8px;border:1px solid #444;background:#222;color:#eee;cursor:pointer}
button.on{background:#3b82f6;border-color:#3b82f6} .bar{height:6px;background:#333;border-radius:3px;margin:16px 0}
.bar i{display:block;height:100%;background:#3b82f6;border-radius:3px}
input{font:inherit;width:100%;padding:10px;background:#222;color:#eee;border:1px solid #444;border-radius:8px}
kbd{background:#333;padding:1px 6px;border-radius:4px;font-size:14px} .keys{color:#888;font-size:14px;margin-top:24px}
pre{white-space:pre-wrap;background:#1a1a1a;padding:16px;border-radius:8px;font-size:14px}
</style></head><body>
<div id="app"></div>
<script>
let clips=[],ans={},i=0,cur={};
const $=s=>document.querySelector(s), audio=new Audio();
async function init(){const r=await (await fetch('/state')).json();clips=r.clips;ans=r.answers;
 i=clips.findIndex(c=>!ans[c]||!ans[c].a); if(i<0)i=clips.length; render();}
function render(){
 if(i>=clips.length){finish();return}
 const c=clips[i]; cur=Object.assign({a:'',c:'',n:''},ans[c]||{});
 $('#app').innerHTML=`<h1>Clip ${i+1} of ${clips.length}</h1><div class="sub">Headphones or monitors, same volume the whole time.</div>
 <div class="bar"><i style="width:${100*i/clips.length}%"></i></div>
 <button id="play">▶ Play again</button>
 <div class="q">Does the top end drop out, or do the hats sound gated / airless?</div>
 <button data-a="y">Yes</button><button data-a="n">No</button>
 <div class="q">How sure?</div>
 <button data-c="1">1 guess</button><button data-c="2">2 fairly</button><button data-c="3">3 certain</button>
 <div class="q">Note (optional, e.g. "I know this track")</div><input id="note" value="${cur.n.replace(/"/g,'&quot;')}">
 <div style="margin-top:20px"><button id="back">← Back</button><button id="next">Next →</button></div>
 <div class="keys"><kbd>Space</kbd> replay · <kbd>Y</kbd>/<kbd>N</kbd> answer · <kbd>1</kbd><kbd>2</kbd><kbd>3</kbd> sure · <kbd>Enter</kbd> next</div>`;
 document.querySelectorAll('[data-a]').forEach(b=>b.onclick=()=>set('a',b.dataset.a));
 document.querySelectorAll('[data-c]').forEach(b=>b.onclick=()=>set('c',b.dataset.c));
 $('#play').onclick=play; $('#next').onclick=next; $('#back').onclick=()=>{if(i>0){i--;render()}};
 mark(); audio.src='/clip/'+c; play();}
function play(){audio.currentTime=0;audio.play()}
function set(k,v){cur[k]=v;mark()}
function mark(){document.querySelectorAll('[data-a]').forEach(b=>b.classList.toggle('on',b.dataset.a==cur.a));
 document.querySelectorAll('[data-c]').forEach(b=>b.classList.toggle('on',b.dataset.c==cur.c));}
async function next(){cur.n=$('#note').value; if(!cur.a||!cur.c){alertless();return}
 ans[clips[i]]=cur; await fetch('/answer',{method:'POST',body:JSON.stringify({clip:clips[i],...cur})}); i++; render();}
function alertless(){$('#next').textContent='Pick Yes/No and 1–3 first'; setTimeout(()=>{const b=$('#next');if(b)b.textContent='Next →'},1500)}
async function finish(){audio.pause();$('#app').innerHTML='<h1>Done. Scoring…</h1>';
 const t=await (await fetch('/score')).text(); $('#app').innerHTML='<h1>Done — results</h1><pre></pre>'; $('pre').textContent=t;}
document.addEventListener('keydown',e=>{if(e.target.tagName=='INPUT'){if(e.key=='Enter')next();return}
 const k=e.key.toLowerCase(); if(k==' '){e.preventDefault();play()} else if(k=='y'||k=='n')set('a',k);
 else if('123'.includes(k)&&k)set('c',k); else if(k=='enter')next();});
init();
</script></body></html>"""


def read_answers():
    rows = list(csv.reader(ANS.open()))
    return rows[0], rows[1:]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="text/plain; charset=utf-8"):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        if self.path == "/state":
            _, rows = read_answers()
            st = {"clips": [r[0] for r in rows],
                  "answers": {r[0]: {"a": r[1], "c": r[2], "n": r[3] if len(r) > 3 else ""} for r in rows if r[1]}}
            return self.send(200, json.dumps(st).encode(), "application/json")
        m = re.fullmatch(r"/clip/(\d\d_[0-9a-f]+\.wav)", self.path)
        if m and (DIR / m.group(1)).is_file():
            return self.send(200, (DIR / m.group(1)).read_bytes(), "audio/wav")
        if self.path == "/score":
            p = subprocess.run([sys.executable, str(SCORE)], capture_output=True, text=True, cwd=ROOT)
            return self.send(200, (p.stdout + p.stderr).encode())
        self.send(404, b"not found")

    def do_POST(self):
        if self.path != "/answer":
            return self.send(404, b"")
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        head, rows = read_answers()
        for r in rows:
            if r[0] == d["clip"]:
                r[1:] = [d["a"], d["c"], d.get("n", "")]
        with ANS.open("w", newline="") as f:
            w = csv.writer(f); w.writerow(head); w.writerows(rows)
        self.send(200, b"ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8777); a = ap.parse_args()
    print(f"ear test on http://localhost:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
