# Chia tap 2 buoc cho PIO, dung chung cho M1, M2, M3.
# Buoc 1: tach TEST (15%) khoi TRAIN CHUNG (85%).
# Buoc 2: tach VAL (15% cua train chung) tu TRAIN CHUNG; phan con lai la TRAIN CON.
# Nhom anh = anh trung MD5 hoac tuong quan anh xam 64x36 > 0.85 (khong tach nhom qua 2 tap).
# Phan tang theo (chuong, tuan). Anh K chi vao train con.
# Dung: python make_split_2buoc.py <PIO_root> <pio_rows.json> <pio_md5.txt> <out.json>
import sys, json, collections, random
import numpy as np
from PIL import Image

root, rows_p, md5_p, out = sys.argv[1:5]
rows = json.load(open(rows_p))
n = len(rows)

X = []
for r in rows:
    with Image.open(f"{root}/images/{r['split']}/{r['name']}.jpg") as im:
        im.draft('L', (320, 180))
        X.append(np.asarray(im.convert('L').resize((64, 36)), float).ravel())
X = np.array(X)
X -= X.mean(1, keepdims=True)
X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
S = X @ X.T
np.fill_diagonal(S, -1)

par = list(range(n))
def f(x):
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x
for i, j in zip(*np.where(np.triu(S > .85, 1))):
    par[f(int(i))] = f(int(j))
key = {r['split'] + '/' + r['name'] + '.jpg': i for i, r in enumerate(rows)}
g = collections.defaultdict(list)
for l in open(md5_p):
    h, p = l.split(); g[h].append(key[p.lstrip('*')])
for v in g.values():
    for o in v[1:]:
        par[f(v[0])] = f(o)
comp = collections.defaultdict(list)
for i in range(n):
    comp[f(i)].append(i)
groups = list(comp.values())


def stratum(v):
    return collections.Counter((rows[i]['pre'], rows[i]['wk']) for i in v).most_common(1)[0][0]


def split_groups(gs, frac, seed):
    """Chon nhom vao phan 'tach' sao cho moi tang dat ~frac so anh. Tra ve (con_lai, tach)."""
    rnd = random.Random(seed)
    st = collections.defaultdict(list)
    for v in gs:
        st[stratum(v)].append(v)
    keep, take = [], []
    for s in sorted(st, key=str):
        cs = st[s]
        if s[0] == 'K':
            keep += cs; continue
        rnd.shuffle(cs); cs.sort(key=len, reverse=True)
        tot = sum(map(len, cs)); goal = {'keep': (1 - frac) * tot, 'take': frac * tot}; have = {'keep': 0, 'take': 0}
        for c in cs:
            t = max(goal, key=lambda k: (goal[k] - have[k]) / goal[k]); have[t] += len(c)
            (keep if t == 'keep' else take).append(c)
    return keep, take


pool, test = split_groups(groups, .15, seed=0)      # Buoc 1
train, val = split_groups(pool, .15, seed=1)         # Buoc 2 (chi dung train chung)

assign = {}
for name, gs in (('train', train), ('val', val), ('test', test)):
    for v in gs:
        for i in v:
            assign[i] = name
res = [dict(name=r['name'], orig=r['split'], buoc1='test' if assign[i] == 'test' else 'train_chung',
            buoc2=assign[i], pre=r['pre'], wk=r['wk'], n=r['n']) for i, r in enumerate(rows)]
json.dump(res, open(out, 'w'))

sp = np.array([assign[i] for i in range(n)])
print('nhom', len(groups))
for a in ['train', 'val', 'test']:
    m = sp == a
    print(a, 'anh', int(m.sum()), 'ga', sum(r['n'] for r, x in zip(rows, sp) if x == a))
print('train_chung anh', int((sp != 'test').sum()))
for a, b in [('test', sp != 'test'), ('val', sp == 'train')]:
    print(a, 'tuong quan lon nhat voi phan train: p50/p95/max',
          np.percentile(S[sp == a][:, b].max(1), [50, 95, 100]).round(3))
c = collections.Counter((r['pre'], r['wk'], r['buoc2']) for r in res)
for s in sorted({(r['pre'], r['wk']) for r in res}, key=str):
    print(s, {k: c[(s[0], s[1], k)] for k in ['train', 'val', 'test']})
