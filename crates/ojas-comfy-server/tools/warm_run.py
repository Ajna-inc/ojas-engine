# Queues the same workflow with several seeds against one server and prints each wall time (first = load).
import json,sys,time,urllib.request
base,out,wfp=sys.argv[1:4]; seeds=[int(s) for s in sys.argv[4:]]
wf=json.load(open(wfp)); ks=[k for k,v in wf.items() if v['class_type']=='KSampler'][0]
def call(p,b=None):
    r=urllib.request.Request(base+p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'}); return json.load(urllib.request.urlopen(r))
for s in seeds:
    wf[ks]['inputs']['seed']=s; t=time.time(); pid=call('/prompt',{'prompt':wf,'client_id':'warm'})['prompt_id']
    while pid not in call('/history/'+pid): time.sleep(0.1)
    h=call('/history/'+pid)[pid]; print('seed',s,'seconds',round(time.time()-t,2),h['status']['status_str'],flush=True)
    img=h['outputs'][[k for k,v in wf.items() if v['class_type']=='SaveImage'][0]]['images'][0]
    open(f'{out}_{s}.png','wb').write(urllib.request.urlopen(base+'/view?filename=%s&subfolder=%s&type=%s'%(img['filename'],img['subfolder'],img['type'])).read())
