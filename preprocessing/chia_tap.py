"""Chia PIO thanh train / val / test (70/15/15) cho bai dem ga (E1, E2).

Cach chia (chay mot lan, sau do khoa, khong chia lai):
  1. Gom nhom: hai anh cung nhom neu trung MD5 hoac tuong quan anh xam 64x36 > nguong (mac dinh 0.85).
     Ca nhom luon vao cung mot tap, de anh gan trung khong lot vao ca train lan test.
  2. Phan tang theo chuong - tuan (C-W1 ... P-W6). Anh K khong co tuan nen vao het train.
  3. Trong moi tang, chia cac nhom theo ti le 70/15/15 so anh (seed co dinh).
  4. In bang kiem tra: so anh, so con moi tap, tuong quan lon nhat giua cac tap.

Khong sua file nao trong Datasets/PIO. Thu muc train/val cua tac gia chi dung de doc anh, khong dung lam cach chia.

Dau ra (trong splits/):
  train.txt, val.txt, test.txt   danh sach anh, moi dong la duong dan tinh tu thu muc goc
  pio_md5.txt                    MD5 tung anh (dung cho tien_xu_ly.py kiem_tra_md5)
  chia_tap.json                  tham so da dung + tung anh: chuong, tuan, so con, nhom, tap

Dung (tu thu muc goc CV_chicken):
  python preprocessing/chia_tap.py [--seed 0] [--nguong 0.85]
"""
import argparse
import collections
import glob
import hashlib
import json
import os

import numpy as np
from PIL import Image

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIO = os.path.join(GOC, 'Datasets', 'PIO')
CHIA = os.path.join(GOC, 'splits')
TAP = ['train', 'val', 'test']
TI_LE = {'train': 0.70, 'val': 0.15, 'test': 0.15}


def dem_con(f):
    # bo khung kich thuoc 0 (5 khung loi cua ban goc), giong C.doc_gt
    n = 0
    for l in open(f):
        v = l.split()
        if len(v) == 5 and float(v[3]) > 0 and float(v[4]) > 0:
            n += 1
    return n


def doc_anh():
    rows = []
    for tap_goc in ['train', 'val']:
        for p in sorted(glob.glob(os.path.join(PIO, 'images', tap_goc, '*.jpg'))):
            ten = os.path.splitext(os.path.basename(p))[0]
            nhan = os.path.join(PIO, 'labels', tap_goc, ten + '.txt')
            v = ten.split('-')
            chuong = v[0]
            tuan = v[1] if chuong != 'K' else 'K'
            rows.append({'anh': f'Datasets/PIO/images/{tap_goc}/{ten}.jpg', 'goc': f'{tap_goc}/{ten}.jpg',
                         'chuong': chuong, 'tuan': tuan, 'so_con': dem_con(nhan) if os.path.isfile(nhan) else 0,
                         'md5': hashlib.md5(open(p, 'rb').read()).hexdigest()})
    return rows


def vector_xam(rows):
    X = []
    for r in rows:
        with Image.open(os.path.join(GOC, r['anh'])) as im:
            im.draft('L', (320, 180))
            a = np.asarray(im.convert('L').resize((64, 36)), dtype=np.float64).ravel()
        a = a - a.mean()
        X.append(a / (np.linalg.norm(a) + 1e-9))
    return np.array(X)


def gom_nhom(rows, S, nguong):
    cha = list(range(len(rows)))

    def goc(i):
        while cha[i] != i:
            cha[i] = cha[cha[i]]
            i = cha[i]
        return i

    def noi(i, j):
        a, b = goc(i), goc(j)
        if a != b:
            cha[max(a, b)] = min(a, b)

    theo_md5 = collections.defaultdict(list)
    for i, r in enumerate(rows):
        theo_md5[r['md5']].append(i)
    for v in theo_md5.values():
        for j in v[1:]:
            noi(v[0], j)
    for i, j in zip(*np.where(np.triu(S, 1) > nguong)):
        noi(int(i), int(j))
    # danh so nhom 0, 1, 2... theo thu tu anh
    so = {}
    return [so.setdefault(goc(i), len(so)) for i in range(len(rows))]


def chia(rows, nhom, seed):
    rng = np.random.default_rng(seed)
    thanh_vien = collections.defaultdict(list)
    for i, g in enumerate(nhom):
        thanh_vien[g].append(i)
    # tang cua nhom = chuong-tuan xuat hien nhieu nhat trong nhom; nhom co anh K vao train
    tang = collections.defaultdict(list)
    tap_nhom = {}
    for g, v in thanh_vien.items():
        if any(rows[i]['chuong'] == 'K' for i in v):
            tap_nhom[g] = 'train'
            continue
        t = collections.Counter(rows[i]['chuong'] + '-' + rows[i]['tuan'] for i in v).most_common(1)[0][0]
        tang[t].append(g)
    for t in sorted(tang):
        ds = list(tang[t])
        rng.shuffle(ds)
        ds.sort(key=lambda g: -len(thanh_vien[g]))  # nhom lon xep truoc, cung co thi giu thu tu ngau nhien
        tong = sum(len(thanh_vien[g]) for g in ds)
        da_co = {k: 0 for k in TAP}
        for g in ds:
            # dua nhom vao tap con thieu nhieu nhat so voi ti le
            k = max(TAP, key=lambda k: TI_LE[k] * tong - da_co[k])
            tap_nhom[g] = k
            da_co[k] += len(thanh_vien[g])
    return [tap_nhom[g] for g in nhom]


def in_bao_cao(rows, tap, S):
    print(f'\n{"Tap":6s} {"So anh":>7s} {"Ti le":>6s} {"So con":>8s} {"It nhat":>8s} {"Trung vi":>9s} {"Nhieu nhat":>11s} {"Anh >300 con":>13s}')
    for k in TAP:
        c = [r['so_con'] for r, t in zip(rows, tap) if t == k]
        print(f'{k:6s} {len(c):7d} {len(c) / len(rows):6.1%} {sum(c):8d} {min(c):8d} {int(np.median(c)):9d} {max(c):11d} '
              f'{sum(x > 300 for x in c):13d}')
    print('\nChuong-tuan: train / val / test')
    dem = collections.Counter((r['chuong'] + '-' + r['tuan'], t) for r, t in zip(rows, tap))
    for ct in sorted({k for k, _ in dem}):
        print(f'  {ct:5s} ' + ' / '.join(str(dem[(ct, k)]) for k in TAP))
    print('\nTuong quan lon nhat giua hai tap (phai <= nguong):')
    tap = np.array(tap)
    for a, b in [('test', 'train'), ('val', 'train'), ('test', 'val')]:
        print(f'  {a} - {b}: {S[np.ix_(tap == a, tap == b)].max():.3f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--nguong', type=float, default=0.85, help='tuong quan anh xam de coi hai anh la gan trung')
    a = p.parse_args()

    print('Doc anh, nhan, MD5...')
    rows = doc_anh()
    print(f'{len(rows)} anh, {sum(r["so_con"] for r in rows)} con')
    print('Tinh tuong quan anh xam 64x36...')
    S = vector_xam(rows)
    S = S @ S.T
    np.fill_diagonal(S, -1)

    nhom = gom_nhom(rows, S, a.nguong)
    print(f'{len(set(nhom))} nhom anh, nhom lon nhat {max(collections.Counter(nhom).values())} anh')
    tap = chia(rows, nhom, a.seed)

    # kiem tra: mot nhom chi o mot tap
    for g in set(nhom):
        assert len({t for t, n in zip(tap, nhom) if n == g}) == 1, f'nhom {g} bi tach qua hai tap'

    os.makedirs(CHIA, exist_ok=True)
    for k in TAP:
        with open(os.path.join(CHIA, k + '.txt'), 'w', encoding='utf-8', newline='\n') as h:
            h.write('\n'.join(r['anh'] for r, t in zip(rows, tap) if t == k) + '\n')
    with open(os.path.join(CHIA, 'pio_md5.txt'), 'w', encoding='utf-8', newline='\n') as h:
        h.write(''.join(f'{r["md5"]} *{r["goc"]}\n' for r in rows))
    out = {'seed': a.seed, 'nguong_tuong_quan': a.nguong, 'ti_le': TI_LE,
           'anh': [{'anh': r['anh'], 'chuong': r['chuong'], 'tuan': r['tuan'], 'so_con': r['so_con'],
                    'nhom': g, 'tap': t} for r, g, t in zip(rows, nhom, tap)]}
    json.dump(out, open(os.path.join(CHIA, 'chia_tap.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    in_bao_cao(rows, tap, S)
    print(f'\nDa ghi splits/train.txt, val.txt, test.txt, pio_md5.txt, chia_tap.json (seed {a.seed}, nguong {a.nguong})')


if __name__ == '__main__':
    main()
