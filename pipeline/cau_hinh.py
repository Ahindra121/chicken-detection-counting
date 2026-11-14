"""Ham dung chung cho ca nhom (bai 1: chi dung PIO): duong dan, doc danh sach va nhan, luu du doan, tham so.

Moi duong dan anh trong file danh sach tinh tu thu muc goc du an (CV_chicken).
Nhan cua anh: thay '/images/' bang '/labels/', duoi anh bang '.txt'.
Code mo hinh cua tung nguoi chi can: doc_ds('pio_train') / doc_ds('pio_test') de lay anh, doc_gt de lay
khung that, luu_du_doan + ten_du_doan de ghi ket qua dung dinh dang cho danh_gia.py. Xem pipeline/README.md.
"""
import json
import os
import time

import numpy as np
from PIL import Image

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = os.path.join(GOC, 'splits')        # file danh sach anh (tao bang preprocessing/tien_xu_ly.py danh_sach)

KQ = os.path.join(GOC, 'ket_qua')
DU_LIEU = os.path.join(KQ, 'du_lieu')      # danh sach rieng tung lan train, anh CLAHE, ...
TRONG_SO = os.path.join(KQ, 'trong_so')    # trong so da train
DU_DOAN = os.path.join(KQ, 'du_doan')      # du doan (JSON) cua tung mo hinh tren tung tap
BAO_CAO = os.path.join(KQ, 'bao_cao')      # ket qua danh gia
THAM_SO = os.path.join(KQ, 'tham_so.json')  # tham so da chon tren val (dung chung)
for _d in (DU_LIEU, TRONG_SO, DU_DOAN, BAO_CAO):
    os.makedirs(_d, exist_ok=True)

MAX_DET = 1500  # bat buoc: anh PIO co toi 1.151 con


# ---------------- duong dan, danh sach ----------------
def tuyet_doi(p):
    return p if os.path.isabs(p) else os.path.join(GOC, p)


def doc_ds(ten):
    """ten: 'pio_train', 'pio_test', 'goi_y_val', 'e2_train', ... (trong splits/ hoac ket_qua/du_lieu/)
    hoac duong dan file .txt (vd val tu tach: ket_qua/du_lieu/m2_val.txt)."""
    for f in (ten, os.path.join(SPLIT, ten + '.txt'), os.path.join(DU_LIEU, ten + '.txt'), tuyet_doi(ten)):
        if os.path.isfile(f):
            return [l.strip() for l in open(f, encoding='utf-8') if l.strip()]
    raise FileNotFoundError(f'Khong tim thay danh sach "{ten}". Da chay preprocessing/tien_xu_ly.py danh_sach chua?')


def ghi_ds(f, ds):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f, 'w', encoding='utf-8', newline='\n') as h:
        h.write('\n'.join(ds) + '\n')
    return f


def nhan_cua(anh):
    a = anh.replace('\\', '/')
    if '/images/' not in a:
        return None
    a = '/labels/'.join(a.rsplit('/images/', 1))
    return tuyet_doi(os.path.splitext(a)[0] + '.txt')


def doc_gt(anh, W=None, H=None):
    """Khung that (pixel x1,y1,x2,y2). Bo khung kich thuoc 0 (loi gan nhan). Khong co nhan -> mang rong."""
    f = nhan_cua(anh)
    if f is None or not os.path.isfile(f):
        return np.zeros((0, 4))
    a = np.array([[float(v) for v in l.split()] for l in open(f) if l.strip()]).reshape(-1, 5)
    a = a[(a[:, 3] > 0) & (a[:, 4] > 0)]
    if W is None:
        W, H = Image.open(tuyet_doi(anh)).size
    return np.c_[(a[:, 1] - a[:, 3] / 2) * W, (a[:, 2] - a[:, 4] / 2) * H,
                 (a[:, 1] + a[:, 3] / 2) * W, (a[:, 2] + a[:, 4] / 2) * H]


def kiem_tra_da_don(ds):
    """Dung neu nhan chua don (con khung rong/cao bang 0). M3 doc thang file nhan nen phai don truoc khi train."""
    loi = []
    for p in ds:
        f = nhan_cua(p)
        if f and os.path.isfile(f):
            for l in open(f):
                v = l.split()
                if len(v) == 5 and (float(v[3]) <= 0 or float(v[4]) <= 0):
                    loi.append(os.path.basename(f))
                    break
    if loi:
        raise SystemExit(f'Nhan chua don: {len(loi)} file con khung kich thuoc 0 ({", ".join(loi[:5])}). '
                         'Chay `python preprocessing/tien_xu_ly.py don_nhan` truoc.')


# ---------------- du doan ----------------
def luu_du_doan(f, du_doan, **meta):
    """du_doan: {anh: (boxes Nx4, scores N)}"""
    out = {k: np.c_[b, s].round(3).tolist() if len(s) else [] for k, (b, s) in du_doan.items()}
    json.dump({'meta': meta, 'du_doan': out}, open(f, 'w'))
    print('Da luu', f)


def doc_du_doan(f):
    d = json.load(open(f))
    out = {}
    for k, v in d['du_doan'].items():
        a = np.array(v, float).reshape(-1, 5)
        out[k] = (a[:, :4], a[:, 4])
    return out, d.get('meta', {})


def ten_du_doan(mo_hinh, nhan, ds):
    return os.path.join(DU_DOAN, f'{mo_hinh}_{nhan}_{os.path.basename(ds).replace(".txt", "")}.json')


# ---------------- tham so dung chung ----------------
def doc_tham_so():
    return json.load(open(THAM_SO)) if os.path.isfile(THAM_SO) else {}


def ghi_tham_so(mo_hinh, **kv):
    t = doc_tham_so()
    t.setdefault(mo_hinh, {}).update(kv)
    json.dump(t, open(THAM_SO, 'w'), indent=1, ensure_ascii=False)
    print('tham_so.json', mo_hinh, kv)


# ---------------- hinh hoc ----------------
def iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[:, 2]) - np.maximum(a[:, None, 0], b[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[:, 3]) - np.maximum(a[:, None, 1], b[:, 1]), 0, None)
    i = ix * iy
    ar = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    br = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (ar[:, None] + br - i + 1e-9)


class DongHo:
    def __init__(self):
        self.t = time.time()

    def __call__(self):
        return round(time.time() - self.t, 1)
