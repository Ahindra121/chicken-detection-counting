import sys, json, collections, re
import numpy as np
from PIL import Image, ImageDraw
root=sys.argv[1]; rows=json.load(open(sys.argv[2])); md5=sys.argv[3]; out=sys.argv[4]
R={r['split']+'/'+r['name']+'.jpg':r for r in rows}
g=collections.defaultdict(list)
for l in open(md5):
    h,p=l.split(); p=p.lstrip('*'); g[h].append(p)
d=[v for v in g.values() if len(v)>1]
print('groups',len(d),'files in groups',sum(map(len,d)))
val_leak=set()
for v in d:
    if any(x.startswith('train') for x in v):
        val_leak|={x for x in v if x.startswith('val')}
print('val images exact dup of a train image',len(val_leak),'/ 452 =',round(len(val_leak)/452,3))
same=diff=0; deltas=[]; ex=[]
def load(p):
    r=R[p]; return np.array([[float(x) for x in l.split()] for l in open(f"{root}/labels/{r['split']}/{r['name']}.txt") if l.strip()])
def iou(a,b):
    ax1=a[:,0]-a[:,2]/2;ay1=a[:,1]-a[:,3]/2;ax2=a[:,0]+a[:,2]/2;ay2=a[:,1]+a[:,3]/2
    bx1=b[:,0]-b[:,2]/2;by1=b[:,1]-b[:,3]/2;bx2=b[:,0]+b[:,2]/2;by2=b[:,1]+b[:,3]/2
    ix=np.clip(np.minimum(ax2[:,None],bx2)-np.maximum(ax1[:,None],bx1),0,None); iy=np.clip(np.minimum(ay2[:,None],by2)-np.maximum(ay1[:,None],by1),0,None)
    i=ix*iy; u=((ax2-ax1)*(ay2-ay1))[:,None]+((bx2-bx1)*(by2-by1))-i; return i/(u+1e-9)
recs=[]
for v in d:
    a=load(v[0])
    for o in v[1:]:
        b=load(o); n1,n2=len(a),len(b)
        M=iou(a[:,1:],b[:,1:]); m=int((M.max(1)>.5).sum())
        recs.append((v[0],o,n1,n2,m,round(2*m/(n1+n2),3)))
recs.sort(key=lambda x:x[5])
f=np.array([r[5] for r in recs]); dn=np.array([abs(r[2]-r[3]) for r in recs]); nn=np.array([max(r[2],r[3]) for r in recs])
print('pairs',len(recs),'identical count',(dn==0).sum(),'mean |dn|',dn.mean().round(2),'rel',(dn/nn).mean().round(4),'median agreement F1@.5',np.median(f).round(3),'min',f.min(),'p10',np.percentile(f,10).round(3))
print('worst',recs[:6])
json.dump(sorted(val_leak),open(out,'w'))
