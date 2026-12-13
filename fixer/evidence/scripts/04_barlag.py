import json,glob,numpy as np,soundfile as sf,librosa,collections
ROOT=''
SR=44100; FR=4096
win=np.hanning(FR)
fr=np.fft.rfftfreq(FR,1/SR)
HFm=(fr>=10000)&(fr<16000); MIDm=(fr>=1000)&(fr<5000)
bands=[2000,4000,6000,8000,10000,12000,14000,16000,18000,20000]
def spec(m,s):
    if s<0 or s+FR>len(m): return None
    return np.abs(np.fft.rfft(m[s:s+FR]*win))**2+1e-12
def ratio(P): return 10*np.log10(P[HFm].sum()/P[MIDm].sum())
def feat(m,s,n=3):  # mel<8k + chroma over n frames centred at s, no HF
    seg=m[max(0,s-FR*(n//2)):s+FR*(n//2+1)]
    if len(seg)<FR*n: return None
    M=librosa.feature.melspectrogram(y=seg,sr=SR,n_fft=2048,hop_length=512,n_mels=40,fmax=8000)
    C=librosa.feature.chroma_stft(y=seg,sr=SR,n_fft=2048,hop_length=512)
    v=np.r_[np.log(M+1e-9).ravel()/5,C.ravel()*2]; return v-v.mean()
out=[];shapes=[];ctrl=[]
rng=np.random.default_rng(2)
for f in sorted(glob.glob(ROOT+'fixer/runs/scan/*.artifacts.json')):
    r=json.load(open(f)); c=r['curves']; rat=np.array(c['hf_ratio_db']); med=np.array(c['hf_ratio_local_med'])
    hc=[x for x in r['regions'] if 'hf_collapse' in x['types']]
    if not hc: continue
    try:
        side=json.load(open(ROOT+r['file'].replace('.wav','.json'))); bpm=(side.get('spec') or {}).get('bpm')
    except FileNotFoundError: bpm=None
    y,_=sf.read(ROOT+r['file'],always_2d=True); m=y.mean(1).astype(np.float32)
    if not bpm:
        bpm=float(np.atleast_1d(librosa.beat.beat_track(y=m,sr=SR)[0])[0])
    bar=int(round(4*60/bpm*SR))
    flagged=set()
    for x in hc:
        a,b=x['frames']; flagged|=set(range(a,b))
    def check(i):
        s=min(i*FR,len(m)-FR); P=spec(m,s)
        ctxr=[ratio(spec(m,j*FR)) for j in range(max(0,i-20),min(r['latent_frames']-1,i+21)) if j not in flagged and abs(j-i)>1 and spec(m,j*FR) is not None]
        cr=np.median(ctxr); q=feat(m,s)
        res=[]
        for k in (-4,-2,-1,1,2,4):
            t=s+k*bar; Q=spec(m,t)
            if Q is None: continue
            g=feat(m,t); sim=float(q@g/np.linalg.norm(q)/np.linalg.norm(g)) if (g is not None and q is not None) else np.nan
            res.append((k,ratio(Q)-cr,sim))
        return ratio(P)-cr,res,cr,P
    for x in hc:
        a,b=x['frames']; i=a+int(np.argmin(rat[a:b]-med[a:b]))
        dev,res,cr,P=check(i)
        # deficit shape on worst frame vs context mean spectrum
        ctxP=np.mean([spec(m,j*FR) for j in range(max(0,i-20),min(r['latent_frames']-1,i+21)) if j not in flagged and abs(j-i)>1],0)
        d=10*np.log10(P/ctxP); d=d-d[MIDm].mean()
        shapes.append([float(d[(fr>=lo)&(fr<hi)].mean()) for lo,hi in zip(bands[:-1],bands[1:])])
        out.append(dict(file=r['file'],i=i,t=round(i*FR/SR,2),bpm=bpm,dev=round(dev,1),lags=[(k,round(v,1),round(s,3)) for k,v,s in res]))
    for _ in range(4 if r["latent_frames"]>60 else 0):
        i=int(rng.integers(25,r['latent_frames']-25))
        if i in flagged: continue
        dev,res,cr,P=check(i)
        if dev>-3: ctrl.append(dict(dev=dev,lags=res))
json.dump(dict(rows=out,shapes=shapes,ctrl=[dict(dev=float(c['dev']),lags=[(k,float(v),float(s)) for k,v,s in c['lags']]) for c in ctrl]),open('fixer/evidence/data/04_barlag.json','w'))
S=np.array(shapes); print('n',len(out),'worst-frame deficit vs mids, bands',bands[:-1]); print(' p25',np.percentile(S,25,0).round(1)); print(' p50',np.median(S,0).round(1)); print(' p75',np.percentile(S,75,0).round(1))
def summar(rows,name):
    n=len(rows); anyh=0; dark_all=0; simh=[];allsim=[]
    for x in rows:
        L=x['lags']; h=[l for l in L if l[1]>-3]; dk=[l for l in L if l[1]<-9]
        anyh+= bool(h); dark_all+= (len(dk)>=len(L)/2 and len(L)>0)
        if h: simh.append(max(l[2] for l in h))
        allsim+= [l[2] for l in L]
    print(f'{name}: n={n}  has healthy bar-lag copy: {anyh/n:.2f}   ≥half of bar-lag copies also dark(<-9dB): {dark_all/n:.2f}   best healthy-copy sim median {np.nanmedian(simh):.3f}  all-lag sim median {np.nanmedian(allsim):.3f}')
summar(out,'COLLAPSE'); summar(ctrl,'CONTROL (healthy random frames)')
ctrl_dark=np.mean([np.mean([l[1]<-9 for l in c['lags']]) for c in ctrl if c['lags']]); print('control: fraction of bar-lag copies that are dark (<-9 dB):',round(float(ctrl_dark),3))
col_dark=np.mean([np.mean([l[1]<-9 for l in c['lags']]) for c in out if c['lags']]); print('collapse: fraction of bar-lag copies that are dark (<-9 dB):',round(float(col_dark),3))
