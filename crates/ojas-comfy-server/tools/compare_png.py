import sys,numpy as np
from PIL import Image
a=np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype(np.float64); b=np.asarray(Image.open(sys.argv[2]).convert('RGB')).astype(np.float64)
mse=((a-b)**2).mean(); psnr=99.0 if mse==0 else 10*np.log10(255**2/mse)
# global SSIM over 8x8 blocks, grayscale
def gray(x): return x@np.array([.299,.587,.114])
ga,gb=gray(a),gray(b); k=8; H,W=ga.shape; s=[]
for y in range(0,H-k+1,k):
    for x in range(0,W-k+1,k):
        p,q=ga[y:y+k,x:x+k],gb[y:y+k,x:x+k]; mp,mq=p.mean(),q.mean(); vp,vq=p.var(),q.var(); cv=((p-mp)*(q-mq)).mean()
        c1,c2=(0.01*255)**2,(0.03*255)**2; s.append(((2*mp*mq+c1)*(2*cv+c2))/((mp*mp+mq*mq+c1)*(vp+vq+c2)))
print(f'PSNR {psnr:.2f} dB  SSIM {np.mean(s):.4f}  identical pixels {(a==b).all(axis=2).mean()*100:.1f}%  max abs diff {np.abs(a-b).max():.0f}')
