#!/usr/bin/env python3
"""Conformance runner: every local workflow template through a stock server and through ours.

Both servers get the same dummy model files (one byte each, named as the template asks) and the same
API prompt, which the unmodified frontend makes from the template (loadGraphData + graphToPrompt) in
headless Chromium. Ours runs on its stand-in engine (--mock): that checks the protocol, validation,
graph execution and node coverage, not pictures. Stock runs on the CPU; with one-byte weights it can
only run templates that load no model, so those are the ones whose output pictures are compared.

usage: conformance.py OUTDIR [--limit N] [--only SUBSTR]
env:   PW_CHROMIUM (browser executable), OJAS_SERVER (ojas-comfy-server binary), STOCK_DIR, STOCK_PY
"""
import json, os, re, subprocess, sys, time, glob, zlib, struct, urllib.request, urllib.error, signal

OUT = os.path.abspath(sys.argv[1]); os.makedirs(OUT, exist_ok=True)
limit = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
only = sys.argv[sys.argv.index('--only') + 1] if '--only' in sys.argv else None
# --prompts FILE reuses the API prompts of an earlier run (no browser); --ours-only skips the stock server
# (its columns are then empty): the quick loop while adding nodes
prompts_file = sys.argv[sys.argv.index('--prompts') + 1] if '--prompts' in sys.argv else None
ours_only = '--ours-only' in sys.argv
SERVER = os.environ.get('OJAS_SERVER', os.path.expanduser('~/ajna-cs/app-target/release/ojas-comfy-server'))
STOCK = os.environ.get('STOCK_DIR', os.path.expanduser('~/video/ComfyUI'))
STOCK_PY = os.environ.get('STOCK_PY', os.path.expanduser('~/video/comfyui-venv/bin/python'))
SITE = glob.glob(os.path.expanduser('~/video/comfyui-venv/lib/python*/site-packages'))[0]
FE = SITE + '/comfyui_frontend_package/static'
TEMPLATES = SITE + '/comfyui_workflow_templates_json/templates'
FOLDERS = ['diffusion_models', 'unet', 'text_encoders', 'clip', 'vae', 'checkpoints', 'loras', 'controlnet', 'upscale_models',
           'clip_vision', 'vae_approx', 'embeddings', 'model_patches', 'audio_encoders', 'style_models', 'gligen', 'latent_upscale_models']
MODEL_EXT = ('.safetensors', '.ckpt', '.pt', '.pth', '.gguf', '.bin', '.sft', '.onnx')
FRONTEND_ONLY = {'Note', 'MarkdownNote', 'Reroute', 'PrimitiveNode', 'Label (rgthree)'}

def png(path, w=64, h=64):
    raw = b''.join(b'\x00' + bytes(v for x in range(w) for v in (x * 4 % 256, y * 4 % 256, 128)) for y in range(h))
    def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    open(path, 'wb').write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))

def avi(path, w=64, h=48, frames=9, fps=16):
    # a small Motion-JPEG AVI (the container our LoadVideo reads), written here so that no codec library is needed
    import io
    from PIL import Image
    def le(*v): return b''.join(struct.pack('<I', x) for x in v)
    def ck(t, d): return t + le(len(d)) + d + (b'\0' if len(d) % 2 else b'')
    jp = []
    for f in range(frames):
        im = Image.new('RGB', (w, h)); im.putdata([(x * 4 % 256, y * 5 % 256, f * 20 % 256) for y in range(h) for x in range(w)])
        b = io.BytesIO(); im.save(b, 'JPEG', quality=90); jp.append(b.getvalue())
    avih = le(int(1e6 / fps), 0, 0, 0x10, frames, 0, 1, 1 << 20, w, h, 0, 0, 0, 0)
    strh = b'vidsMJPG' + le(0, 0, 0, 1, fps, 0, frames, 1 << 20, 0xffffffff, 0) + struct.pack('<HHHH', 0, 0, w, h)
    strf = le(40, w, h) + struct.pack('<HH', 1, 24) + b'MJPG' + le(w * h * 3, 0, 0, 0, 0)
    strl = b'LIST' + le(4 + len(ck(b'strh', strh)) + len(ck(b'strf', strf))) + b'strl' + ck(b'strh', strh) + ck(b'strf', strf)
    hdrl = b'hdrl' + ck(b'avih', avih) + strl
    movi = b'movi' + b''.join(ck(b'00dc', j) for j in jp)
    body = b'AVI ' + b'LIST' + le(len(hdrl)) + hdrl + b'LIST' + le(len(movi)) + movi
    open(path, 'wb').write(b'RIFF' + le(len(body)) + body)

def walk_nodes(d):
    nodes = list(d.get('nodes', []))
    for sg in d.get('definitions', {}).get('subgraphs', []): nodes += sg.get('nodes', [])
    return nodes

# ---- the templates and the files they name
templates = {}
for f in sorted(glob.glob(TEMPLATES + '/*.json')):
    try: d = json.load(open(f))
    except Exception: continue
    if isinstance(d, dict) and 'nodes' in d: templates[os.path.basename(f)[:-5]] = d
names = sorted(templates)
if only: names = [n for n in names if only in n]
if limit: names = names[:limit]
files, images, videos, audios = set(), set(), set(), set()
for n in names:
    for node in walk_nodes(templates[n]):
        for v in node.get('widgets_values') or []:
            if isinstance(v, str) and v.lower().endswith(MODEL_EXT) and '/' not in v and '\\' not in v: files.add(v)
            elif isinstance(v, str) and re.search(r'\.(png|jpg|jpeg|webp)( \[input\])?$', v, re.I) and '/' not in v: images.add(v.replace(' [input]', ''))
            elif isinstance(v, str) and re.search(r'\.(mp4|webm|mov|mkv|avi)( \[input\])?$', v, re.I) and '/' not in v: videos.add(v.replace(' [input]', ''))
            elif isinstance(v, str) and re.search(r'\.(wav|flac|mp3|ogg|opus|m4a)( \[input\])?$', v, re.I) and '/' not in v: audios.add(v.replace(' [input]', ''))
print(len(names), 'templates;', len(files), 'model names;', len(images), 'input pictures', flush=True)

# ---- the two servers over the same dummy files
root = OUT + '/work'; os.makedirs(root, exist_ok=True)
ours_models, stock_base = root + '/ours/models', root + '/stock'
for f in files:
    for fo in FOLDERS:
        for base in (ours_models, stock_base + '/models'):
            os.makedirs(f'{base}/{fo}', exist_ok=True); p = f'{base}/{fo}/{f}'
            if not os.path.exists(p): open(p, 'wb').write(b'\0')
for base in (root + '/ours/input', stock_base + '/input'):
    os.makedirs(base, exist_ok=True)
    for i in images | {'example.png'}: png(f'{base}/{i}')
    open(base + '/dummy.mp4', 'wb').write(b'\0')
for v in videos | {'example.mp4'}: avi(root + '/ours/input/' + v)
def wav(path, rate=16000, secs=1.0):
    import struct, math
    n = int(rate * secs); pcm = b''.join(struct.pack('<h', int(8000 * math.sin(k * 0.05))) for k in range(n))
    open(path, 'wb').write(b'RIFF' + struct.pack('<I', 36 + len(pcm)) + b'WAVEfmt ' + struct.pack('<IHHIIHH', 16, 1, 1, rate, rate * 2, 2, 16) + b'data' + struct.pack('<I', len(pcm)) + pcm)
for a in audios | {'example.wav'}: wav(root + '/ours/input/' + a)
for d in ('ours/output', 'ours/temp', 'ours/user', 'stock/output', 'stock/temp', 'stock/user'): os.makedirs(f'{root}/{d}', exist_ok=True)

procs = []
def spawn(cmd, log, **kw):
    p = subprocess.Popen(cmd, stdout=open(log, 'w'), stderr=subprocess.STDOUT, **kw); procs.append(p); return p
def stop_all():
    for p in procs:
        if p.poll() is None: p.send_signal(signal.SIGTERM)
    for p in procs:
        try: p.wait(15)
        except Exception: p.kill()
import atexit; atexit.register(stop_all)

PO, PS = 8301, 8302
spawn([SERVER, '--mock', '--port', str(PO), '--frontend', FE, '--models', ours_models.rsplit('/models', 1)[0] + '/models', '--output', root + '/ours/output',
       '--input', root + '/ours/input', '--temp', root + '/ours/temp', '--user', root + '/ours/user'], OUT + '/ours.log')
# our --models wants a folder holding diffusion_models/, ...: the dummy tree is exactly that
env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
if not ours_only: spawn([STOCK_PY, 'main.py', '--cpu', '--port', str(PS), '--base-directory', stock_base, '--disable-all-custom-nodes', '--disable-api-nodes',
       '--dont-print-server', '--output-directory', root + '/stock/output', '--input-directory', root + '/stock/input', '--temp-directory', root + '/stock/temp'],
      OUT + '/stock.log', cwd=STOCK, env=env)

def call(port, path, body=None, timeout=30):
    r = urllib.request.Request(f'http://127.0.0.1:{port}{path}', None if body is None else json.dumps(body).encode(), {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f: return f.status, json.load(f)
    except urllib.error.HTTPError as e:
        try: return e.code, json.load(e)
        except Exception: return e.code, {}
for port in ((PO,) if ours_only else (PO, PS)):
    for _ in range(180):
        try: call(port, '/object_info/KSampler'); break
        except Exception: time.sleep(1)
    else: sys.exit(f'server on {port} did not come up; see {OUT}/*.log')
ours_info = call(PO, '/object_info', timeout=60)[1]; stock_info = {} if ours_only else call(PS, '/object_info', timeout=120)[1]
print('node classes: ours', len(ours_info), 'stock', len(stock_info), flush=True)

# ---- API prompts from the unmodified frontend
prompts = {}
if prompts_file: prompts = json.load(open(prompts_file))
else:
  from playwright.sync_api import sync_playwright
  with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get('PW_CHROMIUM'), args=['--no-sandbox'])
    pg = b.new_page(viewport={'width': 1400, 'height': 900})
    pg.goto(f'http://127.0.0.1:{PS}'); pg.wait_for_function('window.app && window.app.graph', timeout=90000); pg.wait_for_timeout(2000)
    for n in names:
        try:
            r = pg.evaluate("""async (wf) => { await window.app.loadGraphData(wf, true, true, 'x'); const o = await window.app.graphToPrompt(); return o.output; }""", templates[n])
            prompts[n] = r
        except Exception as e:
            prompts[n] = {'__error__': str(e)[:200]}
    b.close()
if not prompts_file: json.dump(prompts, open(OUT + '/prompts.json', 'w'))

def run(port, prompt, wait=40):
    code, r = call(port, '/prompt', {'prompt': prompt, 'client_id': 'conf'})
    if code != 200:
        errs = sorted({(v.get('class_type'), e.get('type')) for v in (r.get('node_errors') or {}).values() for e in v.get('errors', [])})
        return {'validated': False, 'error': (r.get('error') or {}).get('type'), 'node_errors': [list(x) for x in errs]}
    pid = r['prompt_id']; t = time.time()
    while time.time() - t < wait:
        h = call(port, '/history/' + pid)[1]
        if pid in h:
            st = h[pid]['status']; res = {'validated': True, 'status': st['status_str'], 'seconds': round(time.time() - t, 2)}
            if st['status_str'] != 'success':
                for m in st['messages']:
                    if m[0] == 'execution_error': res['message'] = f"{m[1].get('node_type')}: {m[1].get('exception_message', '')[:160].strip()}"
            else:
                res['images'] = [os.path.join(i['subfolder'], i['filename']) for o in h[pid]['outputs'].values() for i in o.get('images', []) if i['type'] == 'output']
            return res
        time.sleep(0.2)
    return {'validated': True, 'status': 'timeout'}

def img_diff(a, b):
    try:
        from PIL import Image; import numpy as np
        x = np.asarray(Image.open(a).convert('RGB'), dtype=float); y = np.asarray(Image.open(b).convert('RGB'), dtype=float)
        if x.shape != y.shape: return 'shape differs'
        m = ((x - y) ** 2).mean(); return 99.0 if m == 0 else round(10 * __import__('math').log10(255 ** 2 / m), 1)
    except Exception as e: return f'{e}'[:40]

rows = []
for n in names:
    pr = prompts[n]; row = {'template': n}
    types = sorted({str(v.get('class_type')) for v in pr.values()}) if '__error__' not in pr else []
    if '__error__' in pr: row.update(result='conversion failed', detail=pr['__error__'])
    else:
        missing = [t for t in types if t not in ours_info]
        row['nodes'] = len(pr); row['missing_in_ours'] = missing
        row['missing_in_stock'] = [t for t in types if t not in stock_info]
        o = run(PO, pr); row['ours'] = o
        if missing: row['result'] = 'unsupported node: ' + ', '.join(missing[:3]) + ('...' if len(missing) > 3 else '')
        elif not o['validated']: row['result'] = 'ours rejects the prompt'
        elif o['status'] != 'success': row['result'] = 'ours fails: ' + o.get('message', o['status'])
        else: row['result'] = 'pass'
        s = {} if ours_only else run(PS, pr); row['stock'] = s
        row['both_validate'] = None if ours_only else o['validated'] == s['validated']
        if o.get('images') and s.get('images'):
            row['psnr'] = img_diff(root + '/ours/output/' + o['images'][0], root + '/stock/output/' + s['images'][0])
    rows.append(row); print(f"{n:55s} {row['result']}", flush=True)
json.dump(rows, open(OUT + '/results.json', 'w'), indent=1)
passed = [r['template'] for r in rows if r['result'] == 'pass']
with open(OUT + '/table.md', 'w') as f:
    f.write(f'{len(rows)} templates; ours passes {len(passed)} (runs to success on the stand-in engine); stock runs to success on {sum(1 for r in rows if r.get("stock", {}).get("status") == "success")} (one-byte weights)\n\n')
    f.write('| template | nodes | ours | stock | both validate | picture PSNR |\n|---|---|---|---|---|---|\n')
    for r in rows:
        st = r.get('stock', {}); stt = 'rejects' if st and not st.get('validated', True) else st.get('status', '')
        f.write(f"| {r['template']} | {r.get('nodes', '')} | {r['result']} | {stt} | {r.get('both_validate', '')} | {r.get('psnr', '')} |\n")
print(len(passed), 'of', len(rows), 'pass')
