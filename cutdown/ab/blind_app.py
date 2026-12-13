#!/usr/bin/env python3
"""Blind A/B for the Cutdown Machine: naive (fade) vs machine (SA3-written ending), sides randomised.
Serves only the pair files; saves cutdown/ab/blind_answers.json; shows the unblinded tally at the end.
Usage: .venv/bin/python cutdown/ab/blind_app.py [--port 8780]"""
import argparse, json, random, re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

AB = Path(__file__).resolve().parent
ANS = AB / "blind_answers.json"
PAIRS = sorted(p.parent for p in AB.glob("*/*/machine.wav"))
rnd = random.Random(5)
TRIALS = []
for k, d in enumerate(rnd.sample(PAIRS, len(PAIRS))):
    one = rnd.choice(["naive", "machine"])
    TRIALS.append(dict(i=k, dir=str(d.relative_to(AB)), one=one, two="machine" if one == "naive" else "naive"))


def tally():
    a = json.loads(ANS.read_text()) if ANS.exists() else {}
    end = {"machine": 0, "naive": 0, "same": 0}; ship = {"machine": 0, "naive": 0, "both": 0, "neither": 0}; rows = []
    for t in TRIALS:
        r = a.get(str(t["i"]))
        if not r:
            continue
        e = "same" if r["end"] == "same" else t[r["end"]]; end[e] += 1
        s = r["ship"] if r["ship"] in ("both", "neither") else t[r["ship"]]; ship[s] += 1
        rows.append(f"{t['dir']:22} better ending: {e:8} would deliver: {s:8} note: {r.get('note', '')}")
    n = sum(end.values())
    return "\n".join([f"Answered {n}/{len(TRIALS)}", "",
                      f"Which ends like a real ending?   machine {end['machine']}   fade {end['naive']}   same {end['same']}",
                      f"Would you deliver it to a client? machine only {ship['machine']}   fade only {ship['naive']}   both {ship['both']}   neither {ship['neither']}",
                      "", *rows])


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Cutdown blind A/B</title><style>
body{font:18px/1.45 -apple-system,system-ui,sans-serif;background:#111;color:#eee;max-width:760px;margin:36px auto;padding:0 20px}
button{font:inherit;padding:11px 18px;margin:4px;border-radius:8px;border:1px solid #444;background:#222;color:#eee;cursor:pointer}
button.on{background:#3b82f6;border-color:#3b82f6} .q{margin:18px 0 6px} .sub{color:#aaa} input{font:inherit;width:100%;padding:10px;background:#222;color:#eee;border:1px solid #444;border-radius:8px}
pre{white-space:pre-wrap;background:#1a1a1a;padding:16px;border-radius:8px;font-size:14px}</style></head><body><div id="app"></div><script>
let T=[],ans={},i=0,cur={},au=new Audio();const $=s=>document.querySelector(s);
async function init(){const r=await(await fetch('/state')).json();T=r.trials;ans=r.answers;i=T.findIndex(t=>!ans[t.i]);if(i<0)i=T.length;i===0?intro():render()}
function intro(){$('#app').innerHTML=`<h1>Cutdown Machine: blind A/B</h1><p>Each pair is the same cutdown (:30, :15 or :06) with two different endings. One is a quick fade, the other is an ending SA3 wrote. Which is which is hidden and shuffled.</p>
<p>Use <b>Last 10 s</b> for the ending, and <b>Full</b> if you want to check the edits too.</p><button onclick="render()">Start →</button>`}
function render(){if(i>=T.length)return finish();const t=T[i];cur=Object.assign({end:'',ship:'',note:''},ans[t.i]||{});
$('#app').innerHTML=`<h1>Pair ${i+1} of ${T.length} <span class="sub">(${t.len})</span></h1>
<div>1: <button data-p="one" data-w="tail">▶ Last 10 s</button><button data-p="one" data-w="full">▶ Full</button></div>
<div>2: <button data-p="two" data-w="tail">▶ Last 10 s</button><button data-p="two" data-w="full">▶ Full</button> <button id="stop">■ Stop</button></div>
<div class="q">Which one ends like a real ending?</div><button data-e="one">1</button><button data-e="two">2</button><button data-e="same">Same / can't tell</button>
<div class="q">Which would you deliver to a client as-is?</div><button data-s="one">1</button><button data-s="two">2</button><button data-s="both">Both</button><button data-s="neither">Neither</button>
<div class="q">Note (optional: splice off the 1? ending on the "and"?)</div><input id="note">
<div id="fb" class="sub"></div><div style="margin-top:14px"><button id="back">← Back</button><button id="next">Next →</button></div>`;
$('#note').value=cur.note;
document.querySelectorAll('[data-p]').forEach(b=>b.onclick=()=>play(b.dataset.p,b.dataset.w));$('#stop').onclick=()=>au.pause();
document.querySelectorAll('[data-e]').forEach(b=>b.onclick=()=>{cur.end=b.dataset.e;mark()});
document.querySelectorAll('[data-s]').forEach(b=>b.onclick=()=>{cur.ship=b.dataset.s;mark()});
$('#next').onclick=next;$('#back').onclick=()=>{if(i>0){i--;render()}};mark()}
function play(w,mode){au.pause();au.src=`/a/${T[i].i}/${w}`;au.onloadedmetadata=()=>{au.currentTime=mode=='tail'?Math.max(0,au.duration-10):0;au.play()};au.load()}
function mark(){document.querySelectorAll('[data-e]').forEach(b=>b.classList.toggle('on',b.dataset.e==cur.end));document.querySelectorAll('[data-s]').forEach(b=>b.classList.toggle('on',b.dataset.s==cur.ship))}
async function next(){if(!cur.end||!cur.ship){$('#fb').textContent='Answer both questions first.';return}cur.note=$('#note').value;
await fetch('/answer',{method:'POST',body:JSON.stringify({i:T[i].i,...cur})});ans[T[i].i]=cur;i++;render()}
async function finish(){au.pause();$('#app').innerHTML='<h1>Done</h1><pre>'+(await(await fetch('/score')).text())+'</pre>'}
init();</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="text/plain; charset=utf-8", extra=None):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        if self.path == "/state":
            a = json.loads(ANS.read_text()) if ANS.exists() else {}
            tr = [dict(i=t["i"], len=t["dir"].split("/")[-1].replace("s", " s")) for t in TRIALS]
            return self.send(200, json.dumps(dict(trials=tr, answers=a)).encode(), "application/json")
        m = re.fullmatch(r"/a/(\d+)/(one|two)", self.path)
        if m and int(m.group(1)) < len(TRIALS):
            t = TRIALS[int(m.group(1))]
            data = (AB / t["dir"] / f"{t[m.group(2)]}.wav").read_bytes()
            rng = self.headers.get("Range")
            if rng:  # seeking to the last 10 s needs byte ranges
                a, _, b = rng.replace("bytes=", "").partition("-")
                a = int(a); b = int(b) if b else len(data) - 1
                return self.send(206, data[a:b + 1], "audio/wav", {"Content-Range": f"bytes {a}-{b}/{len(data)}", "Accept-Ranges": "bytes"})
            return self.send(200, data, "audio/wav", {"Accept-Ranges": "bytes"})
        if self.path == "/score":
            return self.send(200, tally().encode())
        self.send(404, b"not found")

    def do_POST(self):
        if self.path != "/answer":
            return self.send(404, b"")
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        a = json.loads(ANS.read_text()) if ANS.exists() else {}
        a[str(int(d["i"]))] = dict(end=d["end"], ship=d["ship"], note=d.get("note", "")); ANS.write_text(json.dumps(a, indent=1))
        self.send(200, b"ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8780); a = ap.parse_args()
    print(f"cutdown blind A/B on http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
