"""Tien xu ly cho bai chi dung PIO (muc 3 Pipeline.md).

Dataset PIO giu nguyen ban goc cua tac gia, khong sua file nao trong Datasets/PIO.
Ban goc co 5 khung rong bang 0 (loi gan nhan); code bo cac khung nay luc doc nhan (C.doc_gt), khong xoa trong file.

Cach chia train / val / test tao bang preprocessing/chia_tap.py (chay mot lan, da khoa).

Cac lenh (chay tu thu muc goc CV_chicken):
  kiem_tra_md5  so MD5 tung anh voi splits/pio_md5.txt, de chac ban PIO vua tai giong ban nhom da dung
  kiem_tra    kiem tra anh, nhan, so anh, so con va ba tap khong lan vao nhau
  nguong_anh  tinh nguong anh qua toi / qua mo cho demo tren tap train, ghi vao ket_qua/tham_so.json muc 'anh'
"""
import argparse
import collections
import os

import numpy as np

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIO = os.path.join(GOC, 'Datasets', 'PIO')
CHIA = os.path.join(GOC, 'splits')

# so anh, so con mong doi cua tung tap (khong tinh khung kich thuoc 0), lay tu lan chay chia_tap.py --seed 0
MONG_DOI = {'train': (1076, 232642), 'val': (208, 47063), 'test': (203, 47578)}
TONG_ANH = 1487


def kiem_tra_md5(a):
    import hashlib
    sai, thieu = [], []
    dong = [l.split() for l in open(os.path.join(CHIA, 'pio_md5.txt')) if l.strip()]
    for h, p in dong:
        f = os.path.join(PIO, 'images', p.lstrip('*'))
        if not os.path.isfile(f):
            thieu.append(p)
        elif hashlib.md5(open(f, 'rb').read()).hexdigest() != h:
            sai.append(p)
    print(f'{len(dong)} anh: thieu {len(thieu)}, khac MD5 {len(sai)}', thieu[:5], sai[:5])
    print('KET QUA:', 'GIONG BAN NHOM DA DUNG' if not sai and not thieu else 'KHAC BAN CU, KHONG DUNG DUOC CACH CHIA HIEN TAI')


def nhan_cua(p):
    return os.path.join(GOC, os.path.splitext('/labels/'.join(p.rsplit('/images/', 1)))[0] + '.txt')


def kiem_tra(a):
    loi = []
    DS = {t: [l.strip() for l in open(os.path.join(CHIA, t + '.txt')) if l.strip()] for t in MONG_DOI}
    for t, ds in DS.items():
        so_con, thieu, sai, rong = [], 0, 0, 0
        for p in ds:
            f = nhan_cua(p)
            if not os.path.isfile(os.path.join(GOC, p)) or not os.path.isfile(f):
                thieu += 1
                continue
            n = 0
            for l in open(f):
                v = l.split()
                if not v:
                    continue
                if len(v) != 5 or v[0] != '0' or not all(0 <= float(x) <= 1 for x in v[1:]):
                    sai += 1
                elif float(v[3]) <= 0 or float(v[4]) <= 0:
                    rong += 1  # khung kich thuoc 0 cua ban goc, bo khi doc, khong tinh la loi
                else:
                    n += 1
            so_con.append(n)
        ok = not thieu and not sai and len(set(ds)) == len(ds) and (len(ds), sum(so_con)) == MONG_DOI[t]
        print(f'{t:6s} {len(ds):5d} anh {sum(so_con):7d} con | moi anh: it nhat {min(so_con)}, trung vi {int(np.median(so_con))}, '
              f'nhieu nhat {max(so_con)} | thieu anh/nhan {thieu}, dong nhan sai {sai}, khung kich thuoc 0 (bo) {rong}'
              + ('' if ok else '   <-- XEM LAI'))
        if not ok:
            loi.append(t)
    S = {t: set(v) for t, v in DS.items()}
    for x, y in [('test', 'train'), ('val', 'train'), ('test', 'val')]:
        n = len(S[x] & S[y])
        print(f'{x} & {y}: {n} anh chung' + ('' if n == 0 else '   <-- XEM LAI'))
        if n:
            loi.append(x + '&' + y)
    n = len(S['train'] | S['val'] | S['test'])
    print(f'Tong ba tap: {n}/{TONG_ANH} anh' + ('' if n == TONG_ANH else '   <-- XEM LAI'))
    if n != TONG_ANH:
        loi.append('tong so anh')
    # so anh theo chuong - tuan
    dem = collections.Counter()
    for t in MONG_DOI:
        for p in DS[t]:
            ten = os.path.basename(p)
            dem[(ten.split('-')[0], ten.split('-')[1] if ten[0] != 'K' else 'K', t)] += 1
    print('Chuong-tuan: train / val / test')
    for k in sorted({(c, w) for c, w, _ in dem}):
        print(' ', '-'.join(k), ' / '.join(str(dem[k + (t,)]) for t in MONG_DOI))
    print('KET QUA:', 'KHONG CO LOI' if not loi else 'CAN XEM: ' + ', '.join(loi))


def nguong_anh(a):
    """Do do sang trung binh va phuong sai Laplacian tung anh train (resize rong 960, giong demo.py).
    Nguong = he_so x gia tri nho nhat tren train: anh demo duoi nguong la toi / mo hon moi anh mo hinh da hoc."""
    import sys
    import cv2
    from PIL import Image
    sys.path.insert(0, os.path.join(GOC, 'pipeline'))
    import cau_hinh as C
    ds = C.doc_ds('train')
    sang, net = [], []
    for i, p in enumerate(ds, 1):
        rgb = np.asarray(Image.open(C.tuyet_doi(p)).convert('RGB'))
        h, w = rgb.shape[:2]
        if w != 960:
            rgb = cv2.resize(rgb, (960, max(1, round(h * 960 / w))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        sang.append(float(gray.mean()))
        net.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        if i % 200 == 0:
            print(f'{i}/{len(ds)}')
    sang, net = np.array(sang), np.array(net)
    print(f'Do sang: nho nhat {sang.min():.2f}, trung vi {np.median(sang):.2f}')
    print(f'Do net : nho nhat {net.min():.2f}, trung vi {np.median(net):.2f}')
    C.ghi_tham_so('anh', toi=a.he_so * sang.min(), mo=a.he_so * net.min(), sang_min=sang.min(),
                  net_min=net.min(), he_so=a.he_so, ds='train', so_anh=len(ds))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('lenh', choices=['kiem_tra_md5', 'kiem_tra', 'nguong_anh'])
    p.add_argument('--he_so', type=float, default=0.8, help='nguong_anh: nguong = he_so x nho nhat tren train')
    a = p.parse_args()
    {'kiem_tra_md5': kiem_tra_md5, 'kiem_tra': kiem_tra, 'nguong_anh': nguong_anh}[a.lenh](a)
