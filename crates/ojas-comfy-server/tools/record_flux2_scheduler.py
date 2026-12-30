# Records Flux2Scheduler outputs from a stock install (black box). usage: record_flux2_scheduler.py OUT.json
import sys, asyncio, json
sys.path.insert(0,"/home/vinay/video/ComfyUI"); sys.argv_out=sys.argv[1]; sys.argv=[sys.argv[0]]
from comfy.cli_args import args; args.cpu=True
import torch, nodes, types
asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
c=nodes.NODE_CLASS_MAPPINGS["Flux2Scheduler"]; c.hidden=types.SimpleNamespace(unique_id=None,prompt=None,extra_pnginfo=None,dynprompt=None,auth_token_comfy_org=None,api_key_comfy_org=None)

out=[]
for steps in (4,8,20):
    for (w,h) in ((1024,1024),(512,512),(1280,768),(256,256),(2048,2048)):
        r=c.execute(steps,w,h); r=getattr(r,"result",r)
        out.append({"steps":steps,"width":w,"height":h,"sigmas":[round(float(v),7) for v in r[0]]})
json.dump(out,open(sys.argv_out,"w")); print(out[0], out[3])
