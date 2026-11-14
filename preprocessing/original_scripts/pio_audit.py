import sys, os, re, glob, json, collections
import numpy as np
from PIL import Image
root = sys.argv[1]; out = sys.argv[2]
rows=[]; bad=[]; allboxes=[]
for split in ['train','val']:
    imgs = sorted(glob.glob(f'{root}/images/{split}/*'))
    lbls = {os.path.splitext(os.path.basename(p))[0]:p for p in glob.glob(f'{root}/labels/{split}/*.txt')}
    names = {os.path.splitext(os.path.basename(p))[0] for p in imgs}
    print(split,'imgs',len(imgs),'lbls',len(lbls),'lbl-only',sorted(set(lbls)-names)[:5],'img-only',sorted(names-set(lbls))[:5])
    for p in imgs:
        n=os.path.splitext(os.path.basename(p))[0]
        with Image.open(p) as im: W,H=im.size
        m=re.match(r'([A-Z]+)(?:-W(\d))?-(V?)(\d+)',n)
        pre=m.group(1) if m else '?'; wk=m.group(2) if m else None; num=int(m.group(4)) if m else -1
        arr=[]
        if n in lbls:
            for l in open(lbls[n]):
                s=l.split()
                if not s: continue
                if len(s)!=5: bad.append((n,l.strip()[:40])); continue
                arr.append([float(x) for x in s])
        a=np.array(arr) if arr else np.zeros((0,5))
        rows.append(dict(name=n,split=split,pre=pre,wk=wk,num=num,W=W,H=H,n=len(a)))
        if len(a):
            if (a[:,0]!=0).any(): bad.append((n,'class!=0'))
            if ((a[:,1:]<0)|(a[:,1:]>1)).any(): bad.append((n,'range'))
            uniq=len(np.unique(a,axis=0))
            if uniq!=len(a): bad.append((n,f'dupbox {len(a)-uniq}'))
            b=np.c_[a[:,3]*W,a[:,4]*H]
            for w,h in b: allboxes.append((pre,wk,w,h))
tot=sum(r['n'] for r in rows)
print('images',len(rows),'boxes',tot,'bad',len(bad),bad[:8])
print('sizes',collections.Counter((r['W'],r['H']) for r in rows).most_common(6))
c=np.array([r['n'] for r in rows])
print('count pct min/5/25/50/75/95/max',c.min(),*np.percentile(c,[5,25,50,75,95]).astype(int),c.max(),'mean',c.mean().round(1))
print('empty',(c==0).sum())
print('bins',{k:int(((c>=a)&(c<=b)).sum()) for k,(a,b) in {'0':(0,0),'1':(1,1),'2-10':(2,10),'11-50':(11,50),'51-100':(51,100),'101-200':(101,200),'201-300':(201,300),'301-500':(301,500),'>500':(501,9999)}.items()})
g=collections.defaultdict(list)
for r in rows: g[(r['pre'],r['wk'],r['split'])].append(r['n'])
print('pre wk split  imgs  boxes  min med max')
for k in sorted(g,key=str):
    v=np.array(g[k]); print(k,len(v),v.sum(),v.min(),int(np.median(v)),v.max())
b=collections.defaultdict(list)
for pre,wk,w,h in allboxes: b[(pre,wk)].append((w,h))
print('box px: pre wk  n  w p5/50/95  h p5/50/95  ar p5/50/95')
for k in sorted(b,key=str):
    v=np.array(b[k]); ar=v[:,0]/v[:,1]
    print(k,len(v),np.percentile(v[:,0],[5,50,95]).round(0),np.percentile(v[:,1],[5,50,95]).round(0),np.percentile(ar,[5,50,95]).round(2))
v=np.array([(x[2],x[3]) for x in allboxes]); m=np.maximum(v[:,0],v[:,1])
print('overall long side p1/5/50/95/99/max',np.percentile(m,[1,5,50,95,99]).round(0),m.max().round(0))
for t in [16,24,32,48,64,128]: print(' frac long side <',t,(m<t).mean().round(3))
json.dump(rows,open(out,'w'))
