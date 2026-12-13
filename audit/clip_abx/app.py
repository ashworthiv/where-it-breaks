#!/usr/bin/env python3
"""Clipping ABX player. A = unclipped float render, B = the stock MLX writer's clip, X = one of them.
Serves only trials/t??_{A,B,X}.wav and never the key; saves answers.json as you go; scores at the end
with a one-sided binomial p (chance = 50%).

  .venv/bin/python audit/clip_abx/app.py                 # real trials (after make_clip_abx.py)
  .venv/bin/python audit/clip_abx/app.py --dir scratch/clip_abx_standin   # stand-in page test
"""
import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIR = ANS = KEY = None


def p_at_least(k, n):  # one-sided binomial vs chance 0.5
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n


def load_answers():
    return json.loads(ANS.read_text()) if ANS.exists() else {}


def score():
    a = load_answers()
    out = ["Clipping ABX results (chance = 50%)", ""]
    for s, what in (("CTRL", "exaggerated clip, +6 dB drive (setup / attention check)"),
                    ("TEST", "stock writer clip vs unclipped, same gain")):
        ids = [i for i, k in KEY.items() if k["set"] == s and str(i) in a]
        ok = sum(a[str(i)]["x"] == KEY[i]["x_is"] for i in ids)
        n = len(ids)
        if n:
            out.append(f"{s:4} {ok}/{n} correct = {100 * ok / n:.0f}%   p = {p_at_least(ok, n):.4f}   ({what})")
    sure = [i for i, k in KEY.items() if k["set"] == "TEST" and a.get(str(i), {}).get("sure")]
    if sure:
        ok = sum(a[str(i)]["x"] == KEY[i]["x_is"] for i in sure)
        out.append(f"TEST, only trials marked 'sure': {ok}/{len(sure)}   p = {p_at_least(ok, len(sure)):.4f}")
    out += ["", "Per file (TEST only; too few trials per file for a p-value on its own):"]
    for f in sorted({k["file"] for k in KEY.values() if k["set"] == "TEST"}):
        ids = [i for i, k in KEY.items() if k["set"] == "TEST" and k["file"] == f and str(i) in a]
        ok = sum(a[str(i)]["x"] == KEY[i]["x_is"] for i in ids)
        out.append(f"  {f}: {ok}/{len(ids)}")
    out += ["", "How to read it:",
            "- CTRL should be near 100%. If not, check the setup (volume, headphones), not your ears.",
            "- TEST p < 0.05: the stock 16-bit clip is audible on these files at normal level -> FINDINGS #6 stands.",
            "- TEST near 50%: you can't hear it here -> keep the claim to 'the writer throws away headroom'",
            "  (an engineering point), not 'it audibly crunches'. File key: see manifest.json."]
    return "\n".join(out)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Clipping ABX</title><style>
body{font:18px/1.45 -apple-system,system-ui,sans-serif;background:#111;color:#eee;max-width:760px;margin:36px auto;padding:0 20px}
h1{font-size:22px;margin:0 0 6px} .sub{color:#aaa;margin:6px 0 18px}
button{font:inherit;padding:12px 20px;margin:4px;border-radius:8px;border:1px solid #444;background:#222;color:#eee;cursor:pointer}
button.on{background:#3b82f6;border-color:#3b82f6} button.play{min-width:110px}
.track{position:relative;height:34px;background:#222;border-radius:6px;margin:14px 0}
.mark{position:absolute;top:0;bottom:0;width:10px;margin-left:-5px;background:#f59e0b55;border-left:2px solid #f59e0b}
.head{position:absolute;top:0;bottom:0;width:2px;background:#fff}
.q{margin:18px 0 6px} .ok{color:#4ade80} .bad{color:#f87171} .bar{height:6px;background:#333;border-radius:3px}
.bar i{display:block;height:100%;background:#3b82f6;border-radius:3px} pre{white-space:pre-wrap;background:#1a1a1a;padding:16px;border-radius:8px;font-size:15px}
.box{background:#1a1a1a;padding:14px 16px;border-radius:8px;color:#ccc}
</style></head><body><div id="app"></div><script>
let T=[],ans={},i=0,cur={},au=new Audio(),raf;
const $=s=>document.querySelector(s);
async function init(){const r=await(await fetch('/state')).json();T=r.trials;ans=r.answers;
 i=T.findIndex(t=>!ans[t.i]);if(i<0)i=T.length; i===0?intro():render()}
function intro(){$('#app').innerHTML=`<h1>Clipping ABX</h1><div class="box">
<p>Each trial is ~5 seconds of a Stable Audio render. <b>A</b> is the unclipped float render. <b>B</b> is the same audio after the stock writer hard-clips it to ±1 and saves 16-bit. Both are played at the same, lower level so nothing clips on playback.</p>
<p><b>X</b> is secretly A or B. Your job: <b>is X the same as A or the same as B?</b> Replay as often as you like.</p>
<p>Orange lines mark where the clipped peaks are (same for A and B). Listen for crunch, crackle or a flattened transient there.</p>
<p>The first 2 trials are <b>practice</b> with the clipping exaggerated (+6 dB) and show you the answer. A couple of later trials are exaggerated too, on purpose. Guessing is fine, but you have to pick. "Sure" is optional.</p>
<p>Fixed volume the whole time. Headphones are best.</p></div><button id="start">Start →</button>`;$('#start').onclick=render}
function render(){
 if(i>=T.length)return finish();
 const t=T[i];cur=Object.assign({x:'',sure:false},ans[t.i]||{});
 const n=T.filter(x=>!x.train).length;
 $('#app').innerHTML=`<h1 id="title">${t.train?'Practice '+(i+1)+' of 2':'Trial '+(i+1-T.filter(x=>x.train).length)+' of '+n}</h1>
 <div class="bar"><i style="width:${100*i/T.length}%"></i></div>
 <div class="track">${t.marks.map(m=>`<div class="mark" style="left:${m*100}%"></div>`).join('')}<div class="head" id="head" style="left:0"></div></div>
 <button class="play" data-p="A">▶ A</button><button class="play" data-p="B">▶ B</button><button class="play" data-p="X">▶ X</button>
 ${t.train?'<div class="sub">Practice: <b>B is clipped hard</b> (+6 dB into the clipper). Listen to A then B, then X.</div>':''}
 <div class="q">X is the same as…</div><button data-x="A">A</button><button data-x="B">B</button>
 <button id="sure" style="margin-left:24px">sure</button>
 <div id="fb" class="sub"></div>
 <div style="margin-top:16px"><button id="back">← Back</button><button id="next">Next →</button></div>
 <div class="sub" style="font-size:14px">Keys: <b>a</b> <b>b</b> <b>x</b> play · <b>1</b>/<b>2</b> X is A/B · <b>s</b> sure · <b>Enter</b> next</div>`;
 document.querySelectorAll('[data-p]').forEach(b=>b.onclick=()=>play(b.dataset.p));
 document.querySelectorAll('[data-x]').forEach(b=>b.onclick=()=>{cur.x=b.dataset.x;mark()});
 $('#sure').onclick=()=>{cur.sure=!cur.sure;mark()};
 $('#next').onclick=next;$('#back').onclick=()=>{if(i>0){i--;render()}};mark();}
function play(w){au.pause();au.src=`/a/${T[i].i}/${w}`;au.play().catch(()=>{});cancelAnimationFrame(raf);
 const step=()=>{const h=$('#head');if(h&&au.duration)h.style.left=(100*au.currentTime/au.duration)+'%';raf=requestAnimationFrame(step)};step();
 document.querySelectorAll('[data-p]').forEach(b=>b.classList.toggle('on',b.dataset.p==w))}
function mark(){document.querySelectorAll('[data-x]').forEach(b=>b.classList.toggle('on',b.dataset.x==cur.x));
 $('#sure').classList.toggle('on',!!cur.sure)}
async function next(){const t=T[i];if(!cur.x){$('#fb').textContent='Pick X = A or B first.';return}
 const r=await(await fetch('/answer',{method:'POST',body:JSON.stringify({i:t.i,x:cur.x,sure:!!cur.sure})})).json();ans[t.i]=cur;
 if(t.train&&!cur.shown){cur.shown=1;$('#fb').innerHTML=r.correct?'<span class="ok">Right — X was '+r.x+'.</span> Press Next.':'<span class="bad">X was '+r.x+'.</span> Replay A and B to hear it, then Next.';return}
 i++;render()}
async function finish(){au.pause();$('#app').innerHTML='<h1>Done</h1><pre id="score">'+(await(await fetch('/score')).text())+'</pre>'}
document.addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(!T[i])return;
 if('abx'.includes(k)&&k.length==1)play(k.toUpperCase());else if(k=='1'){cur.x='A';mark()}else if(k=='2'){cur.x='B';mark()}
 else if(k=='s'){cur.sure=!cur.sure;mark()}else if(k=='enter')next()});
init();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="text/plain; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        if self.path == "/state":
            tr = [dict(i=i, train=k["set"] == "TRAIN", marks=k["marks"]) for i, k in sorted(KEY.items())]
            return self.send(200, json.dumps(dict(trials=tr, answers=load_answers())).encode(), "application/json")
        m = re.fullmatch(r"/a/(\d+)/([ABX])", self.path)
        if m:
            f = DIR / "trials" / f"t{int(m.group(1)):02d}_{m.group(2)}.wav"
            if f.is_file():
                return self.send(200, f.read_bytes(), "audio/wav")
        if self.path == "/score":
            return self.send(200, score().encode())
        self.send(404, b"not found")

    def do_POST(self):
        if self.path != "/answer":
            return self.send(404, b"")
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        i = int(d["i"])
        if i not in KEY or d.get("x") not in ("A", "B"):
            return self.send(400, b"bad answer")
        a = load_answers()
        a[str(i)] = dict(x=d["x"], sure=bool(d.get("sure")))
        ANS.write_text(json.dumps(a, indent=1))
        k = KEY[i]
        r = dict(correct=d["x"] == k["x_is"], x=k["x_is"]) if k["set"] == "TRAIN" else {}
        self.send(200, json.dumps(r).encode(), "application/json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8783)
    ap.add_argument("--dir", default="audit/clip_abx", help="folder with trials/ and KEY_do_not_open.json")
    a = ap.parse_args()
    DIR = Path(a.dir) if Path(a.dir).is_absolute() else ROOT / a.dir
    ANS = DIR / "answers.json"
    kf = DIR / "KEY_do_not_open.json"
    if not kf.exists():
        raise SystemExit(f"no {kf}: run audit/clip_abx/make_clip_abx.py first")
    KEY = {k["i"]: k for k in json.loads(kf.read_text())}
    print(f"clipping ABX on http://localhost:{a.port}  ({DIR})")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
