import json,glob,os,collections,sys
V=glob.glob(os.path.expanduser('~/video/comfyui-venv/lib/python*/site-packages'))[0]
fs=glob.glob(V+'/comfyui_workflow_templates_json/**/*.json',recursive=True)
use={}
def walk(nodes,acc):
    for n in nodes:
        acc.add(n.get('type'))
for f in fs:
    try: d=json.load(open(f))
    except: continue
    if not isinstance(d,dict) or 'nodes' not in d: continue
    acc=set(); walk(d['nodes'],acc)
    for sg in d.get('definitions',{}).get('subgraphs',[]): walk(sg.get('nodes',[]),acc)
    use[os.path.basename(f)]=sorted(a for a in acc if a)
json.dump(use,open(sys.argv[1],'w'))
c=collections.Counter(t for v in use.values() for t in v)
print(len(use),'workflows',len(c),'distinct types')
for t,n in c.most_common(90): print(n,t)
