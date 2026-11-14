import sys, os, json, collections
import numpy as np
from PIL import Image, ImageDraw
root=sys.argv[1]; rows=json.load(open(sys.argv[2])); out=sys.argv[3]
X=[]
for r in rows:
    p=f"{root}/images/{r['split']}/{r['name']}.jpg"
    with Image.open(p) as im:
        im.draft('L',(320,180)); a=np.asarray(im.convert('L').resize((64,36),Image.BILINEAR),float)
    X.append(a.ravel())
X=np.array(X); X=X-X.mean(1,keepdims=True); X/= (np.linalg.norm(X,axis=1,keepdims=True)+1e-9)
S=X@X.T; np.fill_diagonal(S,-1)
sp=np.array([r['split'] for r in rows]); pre=np.array([r['pre'] for r in rows]); wk=np.array([str(r['wk']) for r in rows])
tr=sp=='train'; va=~tr
best=S[va][:,tr].max(1)
print('val->nearest train corr pct 5/25/50/75/95',np.percentile(best,[5,25,50,75,95]).round(3))
for th in [.8,.9,.95,.98]: print(' val with train neighbor corr>',th,(best>th).mean().round(3))
idx=S[va][:,tr].argmax(1)
same=(pre[va]==pre[tr][idx])&(wk[va]==wk[tr][idx]); print('nearest train same prefix+week',same.mean().round(3))
# connected components
for th in [.85,.9,.95]:
    n=len(rows); par=list(range(n))
    def f(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    a,b=np.where(np.triu(S>th,1))
    for i,j in zip(a,b): par[f(i)]=f(j)
    c=collections.Counter(f(i) for i in range(n)); sz=sorted(c.values(),reverse=True)
    mix=sum(1 for k in c if len({sp[i] for i in range(n) if f(i)==k})>1)
    print('th',th,'components',len(c),'top',sz[:8],'singletons',sum(s==1 for s in sz),'comps spanning train+val',mix)
    if th==.9:
        lab=np.array([f(i) for i in range(n)]); np.save(out+'/comp.npy',lab)
# consecutive similarity inside each group, in number order
for (p,w) in [('C','1'),('C','6'),('P','1'),('P','6')]:
    ids=[i for i,r in enumerate(rows) if r['pre']==p and str(r['wk'])==w and r['split']=='train']
    ids.sort(key=lambda i:rows[i]['num'])
    c=[S[ids[k],ids[k+1]] for k in range(len(ids)-1)]; c=np.array(c)
    print(p,w,'consecutive corr med',np.median(c).round(3),'breaks(<.7)',(c<.7).sum(),'of',len(c),'num range',rows[ids[0]]['num'],rows[ids[-1]]['num'])
