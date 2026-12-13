#!/usr/bin/env python3
"""Caption review page: play each clip, fix each caption field from the controlled vocabulary, save.
Writes the clip's .txt and marks it reviewed in reviewed.json (build_zip should only take reviewed clips).
Usage: .venv/bin/python scripts/caption_review_app.py data/clips/bassoon [--port 8781]"""
import argparse, json, re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

V = {
    "instrument": ["solo bassoon"],
    "articulation": ["legato phrase", "staccato", "tenuto", "marcato", "slurred runs", "tongued runs", "double-tongued", "long tones",
                     "crescendo swell", "decrescendo", "trill", "flutter-tongue", "vibrato", "no vibrato", "glissando", "multiphonic",
                     "ostinato", "bassline"],
    "register": ["low register", "mid register", "high register", "extreme high register", "full range"],
    "dynamics": ["pianissimo", "piano", "mezzo-piano", "mezzo-forte", "forte", "fortissimo", "crescendo", "diminuendo", "sforzando accents"],
    "key": [f"{n} {m}" for m in ("major", "minor") for n in ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]] + ["modal", "chromatic", "atonal", "single pitch"],
    "tempo": ["rubato"] + [f"{b} BPM" for b in range(40, 181, 4)],
    "mood": ["?", "warm", "melancholy", "playful", "mysterious", "tense", "heroic", "tender", "comic", "dark", "pastoral", "urgent", "calm"],
    "room": ["stereo pair, concert hall"],
}
FIELDS = list(V)

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Caption review</title><style>
body{font:17px/1.4 -apple-system,system-ui,sans-serif;background:#111;color:#eee;max-width:820px;margin:30px auto;padding:0 20px}
button,select{font:inherit;padding:9px 14px;margin:3px;border-radius:8px;border:1px solid #444;background:#222;color:#eee}
button{cursor:pointer} .row{display:flex;align-items:center;margin:6px 0} .row label{width:120px;color:#aaa}
.cap{background:#1a1a1a;padding:12px;border-radius:8px;margin:14px 0;font-family:ui-monospace,monospace;font-size:15px}
.bad{border-color:#f59e0b} .sub{color:#999;font-size:14px} .bar{height:6px;background:#333;border-radius:3px;margin:10px 0}.bar i{display:block;height:100%;background:#3b82f6}
</style></head><body><div id="app"></div><script>
let C=[],V={},F=[],i=0,au=new Audio();const $=s=>document.querySelector(s);
async function init(){const r=await(await fetch('/state')).json();C=r.clips;V=r.vocab;F=r.fields;i=Math.max(0,C.findIndex(c=>!c.reviewed));if(C.every(c=>c.reviewed))i=0;render()}
function render(){const c=C[i];const done=C.filter(x=>x.reviewed).length;
$('#app').innerHTML=`<h2>Clip ${i+1} of ${C.length} <span class="sub">(${done} reviewed) ${c.reviewed?'✓':''}</span></h2><div class="bar"><i style="width:${100*done/C.length}%"></i></div>
<button id="play">▶ Play</button><button id="stop">■ Stop</button> <span class="sub">${c.clip} · ${c.dur}s · draft numbers: ${c.hint}</span>
${F.map(f=>`<div class="row"><label>${f}</label><select data-f="${f}" class="${c.fields[f]=='?'?'bad':''}">${V[f].map(o=>`<option ${o==c.fields[f]?'selected':''}>${o}</option>`).join('')}</select>
${f=='mood'?'<button id="prevmood">same as previous</button>':''}</div>`).join('')}
<div class="cap" id="cap"></div>
<button id="back">← Back</button><button id="save">✓ Looks right, save & next</button><button id="skip">Exclude this clip</button>
<div class="sub">Change anything that's wrong. Measured fields (register, dynamics, key, articulation) are guesses from the audio. Mood is yours to pick. "Exclude" drops a clip from training (bad take, noise, cough).</div>`;
document.querySelectorAll('select').forEach(s=>s.onchange=()=>{c.fields[s.dataset.f]=s.value;s.classList.toggle('bad',s.value=='?');cap()});
$('#play').onclick=()=>{au.src='/a/'+c.clip;au.play()};$('#stop').onclick=()=>au.pause();
$('#prevmood').onclick=()=>{if(i>0){c.fields.mood=C[i-1].fields.mood;render()}};
$('#back').onclick=()=>{if(i>0){i--;render()}};$('#save').onclick=()=>save(false);$('#skip').onclick=()=>save(true);cap();au.src='/a/'+c.clip;au.play()}
function cap(){$('#cap').textContent=F.map(f=>C[i].fields[f]).join(', ')}
async function save(ex){const c=C[i];if(!ex&&c.fields.mood=='?'){alert('Pick a mood first');return}
await fetch('/save',{method:'POST',body:JSON.stringify({clip:c.clip,fields:c.fields,exclude:ex})});c.reviewed=true;c.excluded=ex;
if(i<C.length-1){i++;render()}else{au.pause();$('#app').innerHTML='<h2>All '+C.length+' reviewed.</h2><p>Excluded: '+C.filter(x=>x.excluded).length+'. Tell Claude "captions done".</p>'}}
init();</script></body></html>"""


def parse(cap):
    parts = [p.strip() for p in cap.split(",")]
    room = ", ".join(parts[7:]) if len(parts) > 7 else V["room"][0]
    vals = parts[:7] + [room]
    return {f: (vals[k] if k < len(vals) and vals[k] in V[f] else V[f][0]) for k, f in enumerate(FIELDS)}


def make_handler(D):
    REV = D / "reviewed.json"
    def rev():
        return json.loads(REV.read_text()) if REV.exists() else {}
    hints = {}
    try:
        import csv
        for r in csv.DictReader(open(D / "captions_draft.csv")):
            hints[r["clip"]] = f"pitch {r['median_hz']} Hz, key margin {r['key_margin']}, {r['onsets_per_s']} onsets/s"
    except FileNotFoundError:
        pass
    import soundfile as sf

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def send(self, code, body, ctype="text/plain; charset=utf-8"):
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            if self.path == "/":
                return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/state":
                R = rev(); clips = []
                for w in sorted(D.glob("*.wav")):
                    t = w.with_suffix(".txt"); cap = t.read_text().strip() if t.exists() else ""
                    clips.append(dict(clip=w.name, fields=parse(cap), reviewed=w.name in R, excluded=R.get(w.name, {}).get("exclude", False),
                                      dur=round(sf.info(w).duration, 1), hint=hints.get(w.name, "")))
                return self.send(200, json.dumps(dict(clips=clips, vocab=V, fields=FIELDS)).encode(), "application/json")
            m = re.fullmatch(r"/a/([\w\-]+\.wav)", self.path)
            if m and (D / m.group(1)).is_file():
                return self.send(200, (D / m.group(1)).read_bytes(), "audio/wav")
            self.send(404, b"not found")
        def do_POST(self):
            if self.path != "/save":
                return self.send(404, b"")
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            w = D / Path(d["clip"]).name
            if not w.is_file():
                return self.send(404, b"")
            f = {k: d["fields"][k] for k in FIELDS if d["fields"].get(k) in V[k]}
            w.with_suffix(".txt").write_text(", ".join(f[k] for k in FIELDS) + "\n")
            R = rev(); R[w.name] = dict(exclude=bool(d["exclude"])); REV.write_text(json.dumps(R, indent=1))
            self.send(200, b"ok")
    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("clips"); ap.add_argument("--port", type=int, default=8781); a = ap.parse_args()
    D = Path(a.clips).resolve()
    print(f"caption review on http://127.0.0.1:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(D)).serve_forever()
