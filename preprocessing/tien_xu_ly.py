"""Tien xu ly cho bai chi dung PIO (muc 3.3, 3.4 Pipeline.md).

Cac lenh (chay tu thu muc goc CV_chicken):
  kiem_tra_md5  so MD5 tung anh voi splits/pio_md5.txt, de chac ban PIO vua tai giong ban nhom da dung
  don_nhan   don nhan PIO: bo khung rong/cao bang 0, xoa classes.txt thua va file .cache cu, viet lai dataset.yaml
              (ban goc file bi sua chep vao preprocessing/backup_original_labels). Chay lan dau sua 5 file;
              chay lai se khong sua gi.
  danh_sach   tao file danh sach anh tu splits/split_2buoc.json (chia tap da khoa, khong chia lai):
              pio_train / pio_test (chung), goi_y_train_con / goi_y_val (val goi y, khong bat buoc), e2_train / e2_test
  kiem_tra    kiem tra anh, nhan, so anh, so con va cac tap khong lan vao nhau
"""
import argparse
import collections
import json
import os
import shutil

import numpy as np

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIO = os.path.join(GOC, 'Datasets', 'PIO')
CHIA = os.path.join(GOC, 'splits')
SAO_LUU = os.path.join(GOC, 'preprocessing', 'backup_original_labels')

# so anh, so con mong doi (muc 3 Pipeline.md)
MONG_DOI = {'pio_train': (1256, 277024), 'pio_test': (231, 50259),
            'goi_y_train_con': (1066, 237030), 'goi_y_val': (190, 39994),
            'e2_train': (385, 23331), 'e2_test': (1005, 292888)}


def sao_luu(f):
    q = os.path.join(SAO_LUU, os.path.relpath(f, PIO))
    if not os.path.exists(q):
        os.makedirs(os.path.dirname(q), exist_ok=True)
        shutil.copy(f, q)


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


def don_nhan(a):
    sua = bo = 0
    for tap in ['train', 'val']:
        d = os.path.join(PIO, 'labels', tap)
        for ten in sorted(os.listdir(d)):
            f = os.path.join(d, ten)
            if ten == 'classes.txt':  # file thua, khong thuoc anh nao
                sao_luu(f)
                os.remove(f)
                print('Xoa', f)
                continue
            dong = [l for l in open(f) if l.strip()]
            giu = [l for l in dong if float(l.split()[3]) > 0 and float(l.split()[4]) > 0]
            if len(giu) < len(dong):
                sao_luu(f)
                open(f, 'w', newline='\n').write(''.join(giu))
                sua += 1
                bo += len(dong) - len(giu)
        c = os.path.join(PIO, 'labels', tap + '.cache')  # cache cu luu duong dan may tac gia
        if os.path.isfile(c):
            sao_luu(c)
            os.remove(c)
            print('Xoa', c)
    with open(os.path.join(PIO, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        f.write('# PIO da don. Khong dung train/val goc de bao cao (anh val trung train), dung splits/*.txt\n'
                f"path: {PIO.replace(os.sep, '/')}\ntrain: images/train\nval: images/val\n\nnc: 1\nnames: ['ga']\n")
    print(f'Sua {sua} file nhan, bo {bo} khung kich thuoc 0')


def ghi_ds(ten, ds):
    f = os.path.join(CHIA, ten + '.txt')
    with open(f, 'w', encoding='utf-8', newline='\n') as h:
        h.write('\n'.join(ds) + '\n')
    print(f'{ten}: {len(ds)} anh -> {f}')


def danh_sach(a):
    S = json.load(open(os.path.join(CHIA, 'split_2buoc.json')))
    anh = lambda r: f"Datasets/PIO/images/{r['orig']}/{r['name']}.jpg"
    # Tap chung: train / test
    ghi_ds('pio_train', [anh(r) for r in S if r['buoc1'] == 'train_chung'])
    ghi_ds('pio_test', [anh(r) for r in S if r['buoc1'] == 'test'])
    # Val goi y (khong bat buoc): tach tu pio_train theo nhom anh gan giong nhau, nen khong lot anh trung vao val
    ghi_ds('goi_y_train_con', [anh(r) for r in S if r['buoc2'] == 'train'])
    ghi_ds('goi_y_val', [anh(r) for r in S if r['buoc2'] == 'val'])
    # E2: train chuong P (phan nam trong pio_train), test toan bo chuong C
    ghi_ds('e2_train', [anh(r) for r in S if r['pre'] == 'P' and r['buoc1'] == 'train_chung'])
    ghi_ds('e2_test', [anh(r) for r in S if r['pre'] == 'C'])


def nhan_cua(p):
    return os.path.join(GOC, os.path.splitext('/labels/'.join(p.rsplit('/images/', 1)))[0] + '.txt')


def kiem_tra(a):
    loi = []
    DS = {t: [l.strip() for l in open(os.path.join(CHIA, t + '.txt')) if l.strip()] for t in MONG_DOI}
    for t, ds in DS.items():
        so_con, thieu, sai = [], 0, 0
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
                if len(v) != 5 or v[0] != '0' or not all(0 <= float(x) <= 1 for x in v[1:]) or float(v[3]) <= 0 or float(v[4]) <= 0:
                    sai += 1
                else:
                    n += 1
            so_con.append(n)
        n_anh, n_con = MONG_DOI[t]
        ok = len(ds) == n_anh and (n_con is None or sum(so_con) == n_con) and not thieu and not sai and len(set(ds)) == len(ds)
        print(f'{t:16s} {len(ds):5d} anh {sum(so_con):7d} con | moi anh: it nhat {min(so_con)}, trung vi {int(np.median(so_con))}, '
              f'nhieu nhat {max(so_con)} | thieu anh/nhan {thieu}, dong nhan sai {sai}' + ('' if ok else '   <-- XEM LAI'))
        if not ok:
            loi.append(t)
    S = {t: set(v) for t, v in DS.items()}
    for x, y in [('pio_test', 'pio_train'), ('goi_y_val', 'goi_y_train_con'), ('e2_test', 'e2_train')]:
        n = len(S[x] & S[y])
        print(f'{x} & {y}: {n} anh chung' + ('' if n == 0 else '   <-- XEM LAI'))
        if n:
            loi.append(x + '&' + y)
    for x in ['goi_y_train_con', 'goi_y_val', 'e2_train']:
        n = len(S[x] - S['pio_train'])
        print(f'{x} nam trong pio_train: {"dung" if n == 0 else f"SAI, {n} anh ngoai"}')
        if n:
            loi.append(x + ' ngoai pio_train')
    # so anh theo chuong - tuan
    dem = collections.Counter()
    for t in ['pio_train', 'pio_test']:
        for p in DS[t]:
            ten = os.path.basename(p)
            dem[(ten.split('-')[0], ten.split('-')[1] if ten[0] != 'K' else 'K', t)] += 1
    print('Chuong-tuan: train / test')
    for k in sorted({(c, w) for c, w, _ in dem}):
        print(' ', '-'.join(k), ' / '.join(str(dem[k + (t,)]) for t in ['pio_train', 'pio_test']))
    print('KET QUA:', 'KHONG CO LOI' if not loi else 'CAN XEM: ' + ', '.join(loi))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('lenh', choices=['kiem_tra_md5', 'don_nhan', 'danh_sach', 'kiem_tra'])
    a = p.parse_args()
    {'kiem_tra_md5': kiem_tra_md5, 'don_nhan': don_nhan, 'danh_sach': danh_sach, 'kiem_tra': kiem_tra}[a.lenh](a)
