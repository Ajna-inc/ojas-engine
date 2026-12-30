import ast,sys,os,glob,json,re
root=os.path.expanduser('~/video/ComfyUI')
files=[root+'/nodes.py']+sorted(glob.glob(root+'/comfy_extras/*.py'))
api=sorted(glob.glob(root+'/comfy_api_nodes/nodes_*.py'))
def scan(f):
    src=open(f,encoding='utf-8-sig').read(); t=ast.parse(src); out=[]
    for c in [n for n in t.body if isinstance(n,ast.ClassDef)]:
        seg=ast.get_source_segment(src,c) or ''
        v3=any('ComfyNode' in ast.unparse(b) for b in c.bases)
        v1='RETURN_TYPES' in seg or 'INPUT_TYPES' in seg
        if not(v3 or v1): continue
        nid=None
        if v3:
            m=re.search(r'node_id\s*=\s*"([^"]+)"',seg); nid=m.group(1) if m else c.name
        else: nid=c.name
        torch=len(re.findall(r'torch\.|comfy\.(?:sample|model_|sd|utils|samplers)|latent_image|\.to\(',seg))
        out.append((nid,'v3' if v3 else 'v1',torch,len(seg.splitlines()),os.path.basename(f)))
    return out
res=[]
for f in files+api: res+=scan(f)
json.dump(res,open(sys.argv[1],'w'))
print(len(res))
import collections
c=collections.Counter((r[4]=='nodes.py', r[4].startswith('nodes_') ) for r in res)
print(sum(1 for r in res if r[4]=='nodes.py'),'core nodes.py')
print(sum(1 for r in res if r[4] in [os.path.basename(x) for x in api]),'api nodes')
print(sum(1 for r in res if r[4] not in [os.path.basename(x) for x in api] and r[4]!='nodes.py'),'comfy_extras')
