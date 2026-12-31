"""A small page to give every word its time: tap SPACE as each word begins. Only on this computer, nothing is sent out.
  python3 scripts/word_timer.py      then open http://localhost:8766      result: assets/lyrics_words.json"""
import json, os, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "scripts")); from song import SOUND
OUT = os.path.join(ROOT, "assets/lyrics_words.json"); L = json.load(open(os.path.join(ROOT, "assets/lyrics_times.json")))
WORDS = [l["line"].replace("\u2019", "'").translate({ord(c): None for c in ",.?!\"-"}).split() for l in L]      # the same words as lyric_video.py
PAGE = """<!doctype html><meta charset=utf-8><title>Tap the words</title><style>body{margin:0;background:#080a18;color:#e8e2f0;font:18px/1.5 system-ui;display:grid;justify-items:center;padding:28px 20px}main{width:min(760px,100%)}p{color:#a9a6bd}
#now{font-size:34px;min-height:110px;margin:20px 0}#now span{margin-right:12px;opacity:.45}#now span.done{opacity:1;color:#ff9e70}#now span.next{opacity:1;text-decoration:underline}#next{color:#a9a6bd;min-height:27px}audio{width:100%;margin:10px 0}button{font:inherit;color:#e8e2f0;background:#232743;border:1px solid #4a4f78;border-radius:8px;padding:8px 14px;margin-right:8px}kbd{background:#232743;border-radius:5px;padding:1px 7px}</style>
<main><h1>Tap the words</h1><p>Press <b>Play</b>. <b>Tap <kbd>Space</kbd> as each word begins</b> (the underlined one is next). Too fast? Choose Slower. Made a mistake? <kbd>&larr;</kbd> does the line again.</p>
<audio id=a controls src=/song></audio><button id=play>Play / pause</button><button id=slow>Slower</button><button id=again>Do this line again</button><div id=now></div><div id=next></div><p id=msg></p></main>
<script>const W=__WORDS__,S=__STARTS__,T=__TIMES__,$=i=>document.getElementById(i),a=$('a');let i=T.findIndex((t,k)=>t.length<W[k].length);if(i<0)i=W.length;
function draw(){const n=$('now');n.textContent='';if(i>=W.length){n.textContent='All words are timed. You can go back to Claude.';$('next').textContent='';return}W[i].forEach((w,k)=>{const e=document.createElement('span');e.textContent=w;e.className=k<T[i].length?'done':k==T[i].length?'next':'';n.append(e)});$('next').textContent='Line '+(i+1)+' of '+W.length+(i+1<W.length?'. Next: '+W[i+1].join(' '):'')}
function save(){fetch('/save',{method:'POST',body:JSON.stringify(T.map((t,k)=>t.length==W[k].length?t:null))}).then(r=>$('msg').textContent=r.ok?'Saved':'NOT saved')}
function tap(){if(a.paused||i>=W.length)return;T[i].push(Math.round(a.currentTime*1000)/1000);if(T[i].length==W[i].length){i++;save()}draw()}
function again(){if(i>=W.length||(!T[i].length&&i>0))i--;T[i]=[];a.currentTime=Math.max(0,S[i]-3);draw();save()}
addEventListener('keydown',e=>{if(e.code=='Space'){e.preventDefault();if(!e.repeat)tap()}if(e.code=='ArrowLeft'){e.preventDefault();again()}});
$('play').onclick=e=>{e.target.blur();if(a.paused){if(i<W.length&&!T[i].length&&a.currentTime<S[i]-6)a.currentTime=S[i]-3;a.play()}else a.pause()};$('slow').onclick=e=>{e.target.blur();a.playbackRate=a.playbackRate==1?.7:1;e.target.textContent=a.playbackRate==1?'Slower':'Normal speed'};$('again').onclick=e=>{e.target.blur();again()};draw()</script>"""
class H(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def send(s, code, kind, body, extra=()):
        s.send_response(code); [s.send_header(*h) for h in (("Content-Type", kind), ("Content-Length", str(len(body))), *extra)]; s.end_headers(); s.wfile.write(body)
    def do_GET(s):
        if s.path == "/song":
            n = os.path.getsize(SOUND); m = re.match(r"bytes=(\d+)-(\d*)", s.headers.get("Range", "")); a, b = (int(m[1]), min(int(m[2] or n-1), n-1)) if m else (0, n-1)
            with open(SOUND, "rb") as f: f.seek(a); body = f.read(b-a+1)
            return s.send(206 if m else 200, "audio/wav", body, [("Accept-Ranges", "bytes")] + ([("Content-Range", f"bytes {a}-{b}/{n}")] if m else []))
        if s.path != "/": return s.send(404, "text/plain", b"")
        old = json.load(open(OUT)) if os.path.exists(OUT) else []; times = [(old[k] if k < len(old) and old[k] and len(old[k]) == len(w) else []) for k, w in enumerate(WORDS)]; js = lambda x: json.dumps(x).replace("</", "<\\/")
        s.send(200, "text/html; charset=utf-8", PAGE.replace("__WORDS__", js(WORDS)).replace("__STARTS__", js([l["start"] for l in L])).replace("__TIMES__", js(times)).encode())
    def do_POST(s):
        if s.path != "/save" or s.headers.get("Origin", "http://localhost:8766") not in ("http://localhost:8766", "http://127.0.0.1:8766"): return s.send(403, "text/plain", b"")
        t = json.loads(s.rfile.read(int(s.headers["Content-Length"]))); assert len(t) == len(WORDS)
        with open(OUT+".tmp", "w") as f: json.dump(t, f)
        os.replace(OUT+".tmp", OUT); s.send(200, "text/plain", b"ok")
if __name__ == "__main__": print("http://localhost:8766", flush=True); ThreadingHTTPServer(("127.0.0.1", 8766), H).serve_forever()
