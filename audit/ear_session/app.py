#!/usr/bin/env python3
"""Local listening-session player for the SA3 field audit. Serves the page and ONLY the audio files named in
session.json (exact-match whitelist, under audit/outputs/ or cutdown/out/). 127.0.0.1 only. Saves answers.json on every answer.
Usage: python3 audit/ear_session/app.py [--port 8779]   (run build_session.py first)"""
import argparse, json, os, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SESSION = HERE / "session.json"
ANS = HERE / "answers.json"
ALLOWED = [(ROOT / "audit/outputs").resolve(), (ROOT / "cutdown/out").resolve()]
LOCK = threading.Lock()
PORT = 8779


def load_session():
    s = json.loads(SESSION.read_text())
    files = {}
    for q in s["questions"]:
        for f in q["files"]:
            p = (ROOT / f["file"]).resolve()
            if p.is_file() and p.suffix == ".wav" and any(p.is_relative_to(a) for a in ALLOWED):
                files[f["file"]] = p
    return s, files


S, FILES = load_session()
IDS = {q["id"] for q in S["questions"]}


def read_answers():
    return json.loads(ANS.read_text()) if ANS.exists() else {}


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>SA3 listening session</title><style>
body{font:18px/1.45 -apple-system,system-ui,sans-serif;background:#111;color:#eee;max-width:820px;margin:30px auto;padding:0 20px}
h1{font-size:21px;margin:0 0 4px} .sub{color:#aaa;font-size:15px;margin:4px 0 14px}
button{font:inherit;padding:10px 18px;margin:4px 4px 4px 0;border-radius:8px;border:1px solid #444;background:#222;color:#eee;cursor:pointer}
button:hover{border-color:#777} button.on{background:#3b82f6;border-color:#3b82f6} button.stop{padding:10px 14px}
.bar{height:6px;background:#333;border-radius:3px;margin:8px 0 18px}.bar i{display:block;height:100%;background:#3b82f6;border-radius:3px}
.q{font-size:21px;margin:10px 0 4px}.yes{color:#9ca3af;font-size:15px;margin:2px 0 12px}
.file{background:#1a1a1a;border-radius:10px;padding:10px 14px;margin:10px 0}.file .lbl{font-size:15px;color:#bbb;margin-bottom:6px}
.track{position:relative;height:30px;background:#262626;border-radius:6px;margin:8px 0 2px;cursor:pointer}
.mark{position:absolute;top:0;bottom:0;width:12px;margin-left:-6px;background:#f59e0b55;border-left:2px solid #f59e0b;border-right:2px solid #f59e0b}
.seam{position:absolute;top:0;bottom:0;width:0;border-left:2px dashed #f59e0b}
.head{position:absolute;top:0;bottom:0;width:2px;background:#fff;left:0}
.tm{font-size:13px;color:#888;display:flex;justify-content:space-between}
textarea{width:100%;box-sizing:border-box;font:inherit;font-size:16px;background:#1a1a1a;color:#eee;border:1px solid #444;border-radius:8px;padding:10px;min-height:64px;margin-top:6px}
table{border-collapse:collapse;width:100%;font-size:15px}td,th{border-bottom:1px solid #333;padding:6px 8px;text-align:left;vertical-align:top}
tr.go{cursor:pointer}tr.go:hover{background:#1a1a1a}.a-yes{color:#4ade80}.a-no{color:#f87171}.a-unsure{color:#fbbf24}.a-none{color:#666}
.keys{font-size:13px;color:#888;margin-top:14px}
</style></head><body><div id="app">loading...</div><script>
const $=s=>document.querySelector(s);const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let Q=[],ans={},i=0,ctx=null,cache=new Map(),cur=null,raf=0,saveT=0;
const fmt=t=>Math.floor(t/60)+':'+(t%60).toFixed(1).padStart(4,'0');
async function init(){const r=await(await fetch('/state')).json();Q=r.questions;ans=r.answers;ctx=new (window.AudioContext||window.webkitAudioContext)();
 i=Q.findIndex(q=>!ans[q.id]||!ans[q.id].answer);if(i<0)i=Q.length;i===Q.length?summary():(i===0?intro():render())}
function intro(){$('#app').innerHTML=`<h1>SA3 field audit: listening session</h1><div class="sub">${Q.length} questions, about ${Math.round(Q.reduce((a,q)=>a+q.listen_s,0)/60)} min of audio each way. Answers save as you go, so you can quit and resume.</div>
<p>Each question gives you 1 to 3 clips, cut to the part that matters. Orange marks show the spot in question. Replay as much as you want. Trust your ears over the question.</p>
<p>Loop questions repeat the file forever: you hear the last 8 s, then the seam, then the start again.</p>
<button class="on" onclick="render()">Start</button>
<div class="keys">Keys: 1 2 3 play that clip, space stop, y / n / u answer, left / right back / next</div>`}
async function buf(f){if(!cache.has(f)){cache.set(f,fetch('/audio/'+f.split('/').map(encodeURIComponent).join('/')).then(r=>{if(!r.ok)throw new Error(f);return r.arrayBuffer()}).then(a=>ctx.decodeAudioData(a)))}return cache.get(f)}
function prune(){const keep=new Set();[i,i+1].forEach(k=>Q[k]&&Q[k].files.forEach(f=>keep.add(f.file)));for(const k of [...cache.keys()])if(!keep.has(k))cache.delete(k)}
function stop(){if(cur){try{cur.src.onended=null;cur.src.stop()}catch(e){}cur=null}cancelAnimationFrame(raf);document.querySelectorAll('.head').forEach(h=>h.style.left='0%');document.querySelectorAll('[data-p]').forEach(b=>b.classList.remove('on'))}
function frac(s,p){ // playhead fraction on the track
 if(s.loop){const pre=s.end-s.start;return p>=s.start?0.5*(p-s.start)/pre:Math.min(1,0.5+0.5*p/pre)}
 return Math.max(0,Math.min(1,(p-s.start)/(s.end-s.start)))}
async function play(k,from){const q=Q[i],s=q.files[k];if(!s)return;stop();await ctx.resume();const b=await buf(s.file);stop();
 const src=ctx.createBufferSource();src.buffer=b;src.connect(ctx.destination);let off=from==null?s.start:from;
 if(s.loop){src.loop=true;src.loopStart=0;src.loopEnd=b.duration;src.start(0,off)}else{src.start(0,off,s.end-off)}
 const t0=ctx.currentTime;cur={src,k};src.onended=()=>{if(cur&&cur.src===src)stop()};
 document.querySelectorAll('[data-p]').forEach(x=>x.classList.toggle('on',+x.dataset.p===k));
 const step=()=>{if(!cur)return;const el=ctx.currentTime-t0;const p=s.loop?(off+el)%b.duration:off+el;
  const h=$('#h'+k);if(h)h.style.left=(100*frac(s,p))+'%';const t=$('#t'+k);if(t)t.textContent=fmt(p);raf=requestAnimationFrame(step)};step()}
function render(){stop();prune();if(i>=Q.length)return summary();const q=Q[i],a=ans[q.id]||{};
 q.files.forEach(f=>buf(f.file).catch(()=>{}));
 let h=`<h1>Question ${i+1} of ${Q.length} <span class="sub">brief ${esc(q.brief)}: ${esc(q.brief_name)}</span></h1><div class="bar"><i style="width:${100*i/Q.length}%"></i></div>
 <div class="q">${esc(q.question)}</div>`;
 q.files.forEach((f,k)=>{let marks='';
  if(f.loop)marks='<div class="seam" style="left:50%"></div>';
  else f.markers.forEach(m=>{if(m>=f.start&&m<=f.end)marks+=`<div class="mark" style="left:${100*(m-f.start)/(f.end-f.start)}%"></div>`});
  const rng=f.loop?`last ${(f.end-f.start).toFixed(0)} s | seam | first ${(f.end-f.start).toFixed(0)} s, looping`:`${fmt(f.start)} to ${fmt(f.end)}`+(f.markers.length&&!f.loop?'   (orange = '+f.markers.filter(m=>m>=f.start&&m<=f.end).map(fmt).join(', ')+')':'');
  h+=`<div class="file"><div class="lbl"><b>${k+1}.</b> ${esc(f.label)}</div><button data-p="${k}" class="play">&#9654; Play ${k+1}</button><button class="stop" data-s="1">&#9632;</button>
  <div class="track" data-k="${k}">${marks}<div class="head" id="h${k}"></div></div><div class="tm"><span>${rng}</span><span id="t${k}"></span></div></div>`});
 h+=`<div class="yes">Yes means: ${esc(q.yes_means)}</div>
 <button data-a="yes">Yes (y)</button><button data-a="no">No (n)</button><button data-a="unsure">Unsure (u)</button>
 <textarea id="note" placeholder="Note (optional): where, how bad, what you heard">${esc(a.note||'')}</textarea>
 <div style="margin-top:12px"><button id="back">&larr; Back</button><button id="next">Next &rarr;</button></div>
 <div class="keys">Keys: 1 2 3 play, space stop, y / n / u answer, left / right back / next, Esc leaves the note box</div>`;
 $('#app').innerHTML=h;
 document.querySelectorAll('[data-p]').forEach(b=>b.onclick=()=>play(+b.dataset.p));
 document.querySelectorAll('[data-s]').forEach(b=>b.onclick=stop);
 document.querySelectorAll('.track').forEach(t=>t.onclick=e=>{const f=q.files[+t.dataset.k];if(f.loop)return;const r=t.getBoundingClientRect();play(+t.dataset.k,f.start+(e.clientX-r.left)/r.width*(f.end-f.start))});
 document.querySelectorAll('[data-a]').forEach(b=>b.onclick=()=>answer(b.dataset.a));
 $('#note').oninput=()=>{clearTimeout(saveT);saveT=setTimeout(save,400)};$('#note').onblur=save;
 $('#back').onclick=()=>go(-1);$('#next').onclick=()=>go(1);mark()}
function mark(){const a=(ans[Q[i].id]||{}).answer;document.querySelectorAll('[data-a]').forEach(b=>b.classList.toggle('on',b.dataset.a===a))}
async function save(){const q=Q[i];if(!q)return;const o=ans[q.id]||{};const note=$('#note')?$('#note').value:(o.note||'');
 if(!o.answer&&!note)return;ans[q.id]={answer:o.answer||'',note};await fetch('/answer',{method:'POST',body:JSON.stringify({id:q.id,answer:o.answer||'',note})})}
async function answer(a){const q=Q[i];if(!q||!$('#note'))return;const note=$('#note').value;ans[q.id]={answer:a,note};mark();
 await fetch('/answer',{method:'POST',body:JSON.stringify({id:q.id,answer:a,note})})}
async function go(d){clearTimeout(saveT);await save();i=Math.max(0,Math.min(Q.length,i+d));render()}
function summary(){stop();const n=Q.filter(q=>(ans[q.id]||{}).answer).length;
 let h=`<h1>Summary</h1><div class="sub">${n} of ${Q.length} answered. Saved to audit/ear_session/answers.json. Click a row to revisit. Then run <code>.venv/bin/python audit/ear_session/to_findings.py</code>.</div><table><tr><th>#</th><th>Brief</th><th>Question</th><th>Answer</th><th>Note</th></tr>`;
 Q.forEach((q,k)=>{const a=ans[q.id]||{};h+=`<tr class="go" data-k="${k}"><td>${k+1}</td><td>${esc(q.brief)}</td><td>${esc(q.question)}</td><td class="a-${a.answer||'none'}">${esc(a.answer||'(none)')}</td><td>${esc(a.note||'')}</td></tr>`});
 $('#app').innerHTML=h+'</table>';document.querySelectorAll('tr.go').forEach(r=>r.onclick=()=>{i=+r.dataset.k;render()})}
document.addEventListener('keydown',e=>{const ta=document.activeElement&&document.activeElement.tagName==='TEXTAREA';
 if(ta){if(e.key==='Escape')document.activeElement.blur();return}
 if(!Q[i]||e.metaKey||e.ctrlKey)return;const k=e.key.toLowerCase();
 if(['1','2','3'].includes(k))play(+k-1);else if(k===' '){e.preventDefault();stop()}
 else if(k==='y')answer('yes');else if(k==='n')answer('no');else if(k==='u')answer('unsure');
 else if(k==='arrowright'||k==='enter')go(1);else if(k==='arrowleft')go(-1)});
init();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="text/plain; charset=utf-8"):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def host_ok(self):
        return self.headers.get("Host", "") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def do_GET(self):
        if not self.host_ok():
            return self.send(403, b"forbidden")
        path = self.path.split("?")[0]
        if path == "/":
            return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        if path == "/state":
            qs = [{k: v for k, v in q.items() if k != "lead"} for q in S["questions"]]
            with LOCK:
                a = read_answers()
            return self.send(200, json.dumps(dict(questions=qs, answers=a)).encode(), "application/json")
        if path.startswith("/audio/"):
            rel = unquote(path[len("/audio/"):])
            p = FILES.get(rel)  # exact-match whitelist; anything else is a 404
            if p is not None:
                return self.send(200, p.read_bytes(), "audio/wav")
        self.send(404, b"not found")

    def do_POST(self):
        if self.path != "/answer" or not self.host_ok():
            return self.send(404, b"")
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n < 20000:
                raise ValueError
            d = json.loads(self.rfile.read(n))
            qid, ans, note = d["id"], d.get("answer", ""), str(d.get("note", ""))[:4000]
            if qid not in IDS or ans not in ("", "yes", "no", "unsure"):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return self.send(400, b"bad request")
        with LOCK:
            a = read_answers()
            a[qid] = dict(answer=ans, note=note)
            tmp = ANS.with_suffix(".tmp"); tmp.write_text(json.dumps(a, indent=1)); os.replace(tmp, ANS)
        self.send(200, b"{}", "application/json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8779); a = ap.parse_args()
    PORT = a.port
    print(f"listening session on http://127.0.0.1:{PORT}  ({len(S['questions'])} questions, {len(FILES)} audio files)")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
