# The reference Whisper package (large-v3-turbo) on the card: warm and first-call time per clip.
import os,time,sys,statistics,numpy as np,torch
T0=time.time()
clips=sys.argv[1:]; which="openai"
if True:
    import whisper
    m=whisper.load_model("large-v3-turbo",device="cuda",download_root=os.environ.get("WHISPER_ROOT","/media/vinay/Seagate Bac/ojas-models/stt/openai-whisper"))
    def run(a): return m.transcribe(a,fp16=True,condition_on_previous_text=False,verbose=None)["text"]
print(f"{which}: load {time.time()-T0:.1f} s",flush=True)
for i,f in enumerate(clips):
    a=np.fromfile(f,dtype="<f4"); sec=len(a)/16000
    t1=time.time(); txt=run(a); first=time.time()-t1
    ts=[]
    for _ in range(7):
        t1=time.time(); run(a); torch.cuda.synchronize(); ts.append(time.time()-t1)
    print(f"{f.split('/')[-1]}: {sec:.1f}s audio, first call {first*1000:.0f} ms, warm median {statistics.median(ts)*1000:.0f} ms, min {min(ts)*1000:.0f} ms | {txt.strip()[:60]}",flush=True)
