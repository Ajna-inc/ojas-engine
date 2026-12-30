import sys,json,time,os
from playwright.sync_api import sync_playwright
base,outdir=sys.argv[1],sys.argv[2]
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=os.environ.get('CHROMIUM','/opt/chromium.org/chromium-unstable/chrome'),args=['--no-sandbox'])
    pg=b.new_page(viewport={'width':1500,'height':950})
    kinds=[]; errs=[]; failed=[]
    def on_ws(ws):
        ws.on('framereceived',lambda f: kinds.append(json.loads(f)['type']) if isinstance(f,str) and f.startswith('{') else kinds.append('binary'))
    pg.on('websocket',on_ws)
    pg.on('console',lambda m: errs.append(m.text[:200]) if m.type=='error' else None)
    pg.on('response',lambda r: failed.append((r.status,r.url.replace(base,''))) if r.status>=400 and base in r.url else None)
    pg.goto(base); pg.wait_for_function("window.app && window.app.graph && window.app.graph._nodes && window.app.graph._nodes.length>0",timeout=60000)
    pg.wait_for_timeout(3000)
    types=pg.evaluate("window.app.graph._nodes.map(n=>n.type)"); print('graph nodes:',types)
    pg.screenshot(path=outdir+'/ui_loaded.png')
    # make the graph the stock comparison workflow: same prompt, seed, steps, sampler, scheduler
    pg.evaluate("""()=>{
      const set=(n,name,v)=>{const w=n.widgets.find(w=>w.name===name); if(w){w.value=v; if(w.callback) w.callback(v)}};
      for(const n of window.app.graph._nodes){
        if(n.type==='UNETLoader') set(n,'unet_name','z_image_turbo_int8_convrot.safetensors');
        if(n.type==='CLIPLoader') {set(n,'clip_name','qwen_3_4b.safetensors');}
        if(n.type==='VAELoader') set(n,'vae_name','ae.safetensors');
        if(n.type==='KSampler'){set(n,'seed',7);set(n,'steps',9);set(n,'cfg',1.0);set(n,'sampler_name','euler');set(n,'scheduler','simple');set(n,'denoise',1.0);
           const c=n.widgets.find(w=>w.name==='control_after_generate'); if(c) c.value='fixed';}
        if(n.type==='EmptySD3LatentImage'){set(n,'width',1024);set(n,'height',1024)}
        if(n.type==='SaveImage') set(n,'filename_prefix','standalone_ui');
      }
      const te=window.app.graph._nodes.filter(n=>n.type==='CLIPTextEncode');
      // the positive one feeds KSampler.positive
      for(const n of te){const out=n.outputs[0].links.map(l=>window.app.graph.links[l]); const ks=window.app.graph._nodes.find(x=>x.type==='KSampler');
        for(const l of out){ if(l.target_id===ks.id){ const slot=ks.inputs[l.target_slot].name; const w=n.widgets.find(w=>w.name==='text');
          w.value= slot==='positive' ? 'a red ceramic mug on a wooden table by a window, steam rising, soft morning light' : 'blurry, low quality, distorted, watermark, text, static'; } } }
      window.app.graph.setDirtyCanvas(true,true);
    }""")
    pg.wait_for_timeout(1000)
    pg.screenshot(path=outdir+'/ui_ready.png')
    t=time.time()
    pg.get_by_role('button',name='Run').first.click()
    done=None
    for _ in range(900):
        h=pg.evaluate("fetch('/api/history?max_items=5').then(r=>r.json())")
        mine=[v for v in h.values() if v['outputs'] and any('standalone_ui' in json.dumps(o) for o in v['outputs'].values())]
        if mine: done=mine[0]; break
        errhist=[v for v in h.values() if v['status']['status_str']=='error']
        if errhist: print('ERROR',json.dumps(errhist[0]['status'])[:1500]); break
        time.sleep(1)
    print('seconds',round(time.time()-t,1))
    pg.wait_for_timeout(2500)
    pg.screenshot(path=outdir+'/ui_done.png')
    if done:
        img=list(done['outputs'].values())[0]['images'][0]; print('image',img)
        r=pg.request.get(f"{base}/view?filename={img['filename']}&subfolder={img['subfolder']}&type={img['type']}")
        open(outdir+'/ui_picture.png','wb').write(r.body())
    print('ws events seen:',sorted(set(kinds)), 'progress frames:',kinds.count('progress'))
    print('http >=400:',failed[:15]); print('console errors:',errs[:10])
    b.close()
