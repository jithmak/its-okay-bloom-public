"""A small page to time the lyrics by ear: hold SPACE while a line is sung. Only on this computer, nothing is sent out.
  python3 scripts/lyric_timer.py      then open http://localhost:8765      result: assets/lyrics_times.json"""
import http.server, json, os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); A = os.path.join(ROOT, "assets"); OUT = os.path.join(A, "lyrics_times.json"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from song import SOUND as SONG
text = subprocess.run(["textutil", "-convert", "txt", "-stdout", os.path.join(A, "Lyrics.rtf")], capture_output=True, text=True).stdout; LINES = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("[")]
PAGE = """<!DOCTYPE html><html lang=en><meta charset=utf-8><title>Lyric timing</title><meta name=viewport content="width=device-width"><style>
body{margin:0;background:#080a18;color:#e8e2f0;font:18px/1.5 system-ui;display:grid;justify-items:center;padding:28px 20px 60px}main{width:min(760px,100%)}h1{font-size:20px;margin:0 0 4px}p{margin:0 0 14px;color:#a9a6bd}
#now{font-size:32px;line-height:1.3;min-height:84px;margin:18px 0 4px;transition:color .1s}#now.on{color:#ff9e70}#next{color:#a9a6bd;min-height:27px}audio{width:100%;margin:12px 0}button{font:inherit;color:#e8e2f0;background:#232743;border:1px solid #4a4f78;border-radius:8px;padding:8px 14px;margin:0 8px 8px 0;cursor:pointer}button:focus-visible{outline:2px solid #ff9e70}
ol{padding-left:34px;font-size:15px}li{cursor:pointer;padding:3px 6px;border-radius:6px}li.cur{background:#232743}li span{color:#ff9e70;font-variant-numeric:tabular-nums;margin-right:8px}#msg{min-height:27px;color:#ff9e70}kbd{background:#232743;border-radius:5px;padding:1px 7px}</style>
<main><h1>Time the lyrics</h1><p>Press Play. <b>Hold <kbd>Space</kbd> while the line is sung</b>, and let go when it ends. Made a mistake? Press <kbd>&larr;</kbd>: it goes back one line and a few seconds in the song.</p>
<audio id=a src=/song controls preload=auto></audio><div><button id=play>Play / pause</button><button id=back>&larr; Redo last line</button><button id=hold>Hold here instead of Space</button></div><div id=now></div><div id=next></div><div id=msg role=status></div><ol id=list></ol></main><script>
const L=__LINES__,T=__TIMES__,$=i=>document.getElementById(i),a=$('a');let i=T.findIndex(t=>!t||t[1]==null);if(i<0)i=L.length;let on=false;const f=s=>s==null?'':Math.floor(s/60)+':'+(s%60).toFixed(2).padStart(5,'0');
function draw(){$('now').textContent=i<L.length?L[i]:'All lines are timed. You can go back to Claude.';$('now').className=on?'on':'';$('next').textContent=i+1<L.length?'Next: '+L[i+1]:'';$('list').innerHTML='';L.forEach((l,k)=>{const e=document.createElement('li');e.className=k==i?'cur':'';const s=document.createElement('span');s.textContent=T[k]?f(T[k][0])+' – '+f(T[k][1]):'—';e.append(s,l);e.onclick=()=>{i=k;on=false;if(T[k])a.currentTime=Math.max(0,T[k][0]-3);draw()};$('list').append(e)})}
async function save(){try{const r=await fetch('/save',{method:'POST',body:JSON.stringify(T)});$('msg').textContent=r.ok?'Saved: '+T.filter(t=>t&&t[1]!=null).length+' of '+L.length+' lines':'NOT saved'}catch(e){$('msg').textContent='NOT saved. Is the timer still running?'}}
function down(){if(on||i>=L.length||a.paused)return;on=true;T[i]=[a.currentTime,null];draw()}function up(){if(!on)return;on=false;T[i][1]=Math.max(a.currentTime,T[i][0]+.2);i++;draw();save()}
function back(){on=false;if(i>0)i--;const p=T[i]?T[i][0]:a.currentTime;T[i]=null;a.currentTime=Math.max(0,p-4);draw();save()}
addEventListener('keydown',e=>{if(e.code=='Space'){e.preventDefault();if(!e.repeat)down()}if(e.code=='ArrowLeft'){e.preventDefault();back()}},true);addEventListener('keyup',e=>{if(e.code=='Space'){e.preventDefault();up()}},true);
$('play').onclick=()=>{a.paused?a.play():a.pause();document.activeElement.blur()};$('back').onclick=()=>{back();document.activeElement.blur()};$('hold').onpointerdown=down;addEventListener('pointerup',up);a.addEventListener('pause',()=>{if(on){on=false;T[i]=null;draw()}});draw()</script></html>"""
class H(http.server.BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def send(s, code, kind, body, extra=()):
        s.send_response(code); s.send_header("Content-Type", kind); s.send_header("Content-Length", str(len(body))); s.send_header("Cache-Control", "no-store"); [s.send_header(*e) for e in extra]; s.end_headers()
        try: s.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError): pass
    def do_GET(s):
        if s.path == "/song":
            n = os.path.getsize(SONG); m = re.match(r"bytes=(\d+)-(\d*)", s.headers.get("Range", "")); a = int(m[1]) if m else 0; b = min(int(m[2]) if m and m[2] else n-1, n-1)
            with open(SONG, "rb") as f: f.seek(a); body = f.read(b-a+1)
            return s.send(206 if m else 200, "audio/wav", body, [("Accept-Ranges", "bytes")] + ([("Content-Range", f"bytes {a}-{b}/{n}")] if m else []))
        if s.path != "/": return s.send(404, "text/plain", b"")
        old = json.load(open(OUT)) if os.path.exists(OUT) else []; times = [[o["start"], o["end"]] if o.get("start") is not None else None for o in old] if len(old) == len(LINES) else [None]*len(LINES); js = lambda x: json.dumps(x).replace("</", "<\\/")
        s.send(200, "text/html; charset=utf-8", PAGE.replace("__LINES__", js(LINES)).replace("__TIMES__", js(times)).encode())
    def do_POST(s):
        if s.path != "/save" or s.headers.get("Origin", "http://localhost:8765") not in ("http://localhost:8765", "http://127.0.0.1:8765"): return s.send(403, "text/plain", b"")
        t = json.loads(s.rfile.read(int(s.headers["Content-Length"]))); assert len(t) == len(LINES); rows = [dict(line=l, start=round(x[0], 3) if x and x[1] else None, end=round(x[1], 3) if x and x[1] else None) for l, x in zip(LINES, t)]
        with open(OUT+".tmp", "w") as f: json.dump(rows, f, indent=1, ensure_ascii=False)
        os.replace(OUT+".tmp", OUT); s.send(200, "text/plain", b"ok")
if __name__ == "__main__": print(len(LINES), "lines. Open http://localhost:8765", flush=True); http.server.ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
