"""M1 HOG + LinearSVC - ban tham khao (tu ban M1 chay thu truoc day), sua lai de doc dung tap train/val/test moi.

Chi de tham khao, khong phai mo hinh chinh cua nhom (mo hinh chinh: m1_hog_svm.py).
Khac m1_hog_svm.py o 3 diem chinh:
  1. Mau duong cat o VUONG quanh con ga (canh dai x 1,1) roi dua ve 64x64, ga khong bi meo.
  2. Mau am kho lay tu khung phat hien that sau NMS (IoU < 0,2 voi ga that), 2 vong.
  3. HOG bat transform_sqrt=True.
Giu nguyen cach lam cua ban chay thu: lay mau tren 250 anh train, mau am kho tren 50 anh train khac, C = 0,01.

Cac lenh (chay tu thu muc goc CV_chicken):
  python pipeline/m1_tham_khao.py train
  python pipeline/m1_tham_khao.py du_doan --ds val     # -> ket_qua/du_doan/m1_tham_khao_val.json
  python pipeline/m1_tham_khao.py du_doan --ds test
Cham bang danh_gia.py, dung ten muc rieng de khong ghi de nguong cua m1:
  python pipeline/danh_gia.py chon_nguong --du_doan ket_qua/du_doan/m1_tham_khao_val.json --mo_hinh m1_tham_khao
  python pipeline/danh_gia.py do --du_doan ket_qua/du_doan/m1_tham_khao_test.json --mo_hinh m1_tham_khao --nhom
"""
import argparse
import os
import pickle
import random
import sys

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from scipy.signal import fftconvolve
from skimage.feature import hog
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cau_hinh as C  # noqa: E402

SEED = 0
HK = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys', transform_sqrt=True)
# cua so 64 px o cac ti le nay tuong ung khung khoang 26..125 px tren anh goc
TI_LE = [1.25 ** k for k in range(-3, 5)]
F_TRONG_SO = os.path.join(C.TRONG_SO, 'm1_tham_khao.pkl')


def xam(p):
    return np.asarray(Image.open(C.tuyet_doi(p)).convert('L'), np.float32) / 255


def cat64(g, b):
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, g.shape[1]), min(y2, g.shape[0])
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    c = Image.fromarray((g[y1:y2, x1:x2] * 255).astype(np.uint8)).resize((64, 64), Image.BILINEAR)
    return np.asarray(c, np.float32) / 255


def vuong(b):
    """O vuong quanh khung, canh = canh dai x 1,1."""
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    s = max(b[2] - b[0], b[3] - b[1]) / 2 * 1.1
    return [cx - s, cy - s, cx + s, cy + s]


def nms(b, s, th):
    o = s.argsort()[::-1]
    giu = []
    x1, y1, x2, y2 = b.T
    dt = (x2 - x1) * (y2 - y1)
    while len(o):
        i = o[0]
        giu.append(i)
        r = o[1:]
        ix = np.clip(np.minimum(x2[i], x2[r]) - np.maximum(x1[i], x1[r]), 0, None)
        iy = np.clip(np.minimum(y2[i], y2[r]) - np.maximum(y1[i], y1[r]), 0, None)
        I = ix * iy
        o = r[I / (dt[i] + dt[r] - I + 1e-9) <= th]
    return np.array(giu, int)


def lay_mau(p, seed):
    """Toi da 40 mau duong (o vuong quanh ga) va gap 3 lan mau am (IoU < 0,1, co theo co ga trong anh)."""
    rng = np.random.default_rng(seed)
    g = xam(p)
    H, W = g.shape
    gt = C.doc_gt(p, W, H)
    duong, am = [], []
    for i in rng.permutation(len(gt))[:40]:
        c = cat64(g, vuong(gt[i]))
        if c is not None:
            duong.append(hog(c, **HK))
    co = np.maximum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1])
    t = 0
    while len(am) < len(duong) * 3 and t < 3000:
        t += 1
        s = rng.choice(co) * 1.1
        x = rng.uniform(0, max(W - s, 1))
        y = rng.uniform(0, max(H - s, 1))
        b = np.array([[x, y, x + s, y + s]])
        if C.iou(b, gt).max() < .1:
            c = cat64(g, b[0])
            if c is not None:
                am.append(hog(c, **HK))
    return duong, am


def phat_hien(p, w, bias, ti_le, nguong):
    """Quet cua so 64x64 tren kim tu thap anh (tich chap trong so SVM voi ban do HOG), roi NMS 0,3."""
    g = xam(p)
    H, W = g.shape
    B, S = [], []
    w3 = w.reshape(7, 7, 36)
    for sc in ti_le:
        h2, w2 = int(H * sc), int(W * sc)
        im = Image.fromarray((g * 255).astype(np.uint8)).resize((w2, h2), Image.BILINEAR)
        im = np.asarray(im, np.float32) / 255
        f = hog(im, feature_vector=False, **HK)
        f = f.reshape(f.shape[0], f.shape[1], 36)
        m = sum(fftconvolve(f[..., k], w3[::-1, ::-1, k], mode='valid') for k in range(36)) + bias
        ys, xs = np.where(m > nguong)
        for y, x, v in zip(ys, xs, m[ys, xs]):
            B.append([x * 8 / sc, y * 8 / sc, (x * 8 + 64) / sc, (y * 8 + 64) / sc])
            S.append(v)
    if not B:
        return np.zeros((0, 4)), np.zeros(0)
    B, S = np.array(B), np.array(S)
    if len(S) > 20000:
        o = S.argsort()[::-1][:20000]
        B, S = B[o], S[o]
    k = nms(B, S, .3)
    return B[k], S[k]


def train(a):
    ds = C.doc_ds('train')
    random.seed(SEED)
    random.shuffle(ds)
    dung, am_kho = ds[:a.so_anh], ds[a.so_anh:a.so_anh + 50]
    r = Parallel(n_jobs=a.jobs)(delayed(lay_mau)(p, SEED + i) for i, p in enumerate(dung))
    P = [x for d, _ in r for x in d]
    N = [x for _, m in r for x in m]
    print('duong', len(P), 'am', len(N), 'dac trung', len(P[0]), flush=True)
    X = np.array(P + N, np.float32)
    y = np.r_[np.ones(len(P)), -np.ones(len(N))]
    svm = LinearSVC(C=a.C, max_iter=3000, random_state=SEED).fit(X, y)
    print('train acc', round(svm.score(X, y), 4), flush=True)
    for vong in range(2):
        w, b = svm.coef_[0], svm.intercept_[0]
        kq = Parallel(n_jobs=a.jobs)(delayed(phat_hien)(p, w, b, TI_LE[:6], 0.0) for p in am_kho)
        them = []
        for p, (B, S) in zip(am_kho, kq):
            g = xam(p)
            H, W = g.shape
            gt = C.doc_gt(p, W, H)
            m = C.iou(B, gt).max(1) if len(B) else np.zeros(0)
            for bb in B[m < .2][:60]:
                c = cat64(g, bb)
                if c is not None:
                    them.append(hog(c, **HK))
        print('vong', vong, 'mau am kho', len(them), flush=True)
        if them:
            X = np.vstack([X, np.array(them, np.float32)])
            y = np.r_[y, -np.ones(len(them))]
            svm = LinearSVC(C=a.C, max_iter=3000, random_state=SEED).fit(X, y)
    pickle.dump((svm.coef_[0], svm.intercept_[0]), open(F_TRONG_SO, 'wb'))
    C.ghi_tham_so('m1_tham_khao_train', C=a.C, so_anh=a.so_anh, trong_so=os.path.relpath(F_TRONG_SO, C.GOC), seed=SEED)
    print('Da luu', F_TRONG_SO)


def du_doan(a):
    w, b = pickle.load(open(F_TRONG_SO, 'rb'))
    ds = C.doc_ds(a.ds)
    kq = Parallel(n_jobs=a.jobs)(delayed(phat_hien)(p, w, b, TI_LE, a.nguong_score) for p in ds)
    C.luu_du_doan(C.ten_du_doan('m1', 'tham_khao', a.ds), dict(zip(ds, kq)), mo_hinh='m1_tham_khao', ds=a.ds)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('lenh', choices=['train', 'du_doan'])
    p.add_argument('--ds', default='val', help='du_doan: val hoac test')
    p.add_argument('--C', type=float, default=0.01)
    p.add_argument('--so_anh', type=int, default=250, help='so anh train dung de lay mau')
    p.add_argument('--nguong_score', type=float, default=-0.5, help='du_doan: luu moi khung co diem SVM tren muc nay')
    p.add_argument('--jobs', type=int, default=6)
    a = p.parse_args()
    {'train': train, 'du_doan': du_doan}[a.lenh](a)
