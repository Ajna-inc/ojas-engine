import json,sys,time,urllib.request
base=sys.argv[1]; out=sys.argv[2]
wf=json.load(open(sys.argv[3]))
def post(p,b):
    r=urllib.request.Request(base+p,json.dumps(b).encode(),{'Content-Type':'application/json'})
    try: return json.load(urllib.request.urlopen(r))
    except urllib.error.HTTPError as e: return {'http':e.code,'body':json.load(e)}
def get(p): return json.load(urllib.request.urlopen(base+p))
for n in range(int(sys.argv[4]) if len(sys.argv)>4 else 2):
    t=time.time(); r=post('/prompt',{'prompt':wf,'client_id':'proto'}); print('queued',r); pid=r['prompt_id']
    while True:
        h=get('/history/'+pid)
        if pid in h: break
        time.sleep(0.2)
    dt=time.time()-t
    st=h[pid]['status']; print('run',n,'seconds',round(dt,2),st['status_str'],[m[0] for m in st['messages']])
    if st['status_str']!='success': print(json.dumps(st)[:1500]); sys.exit(1)
    img=h[pid]['outputs']['9']['images'][0]
    data=urllib.request.urlopen(base+'/view?filename=%s&subfolder=%s&type=%s'%(img['filename'],img['subfolder'],img['type'])).read()
    open(f'{out}_{n}.png','wb').write(data); print('saved',f'{out}_{n}.png',len(data))
