"""
M1 cai tien - HOG + LinearSVM cho bai toan dem ga PIO.
Ban tot nhat trong cac huong da thu tren mau nho (train 80 anh, val 30 anh, seed 0).
File nay doc lap, khong sua m1_hog_svm.py. Chay lenh tu thu muc goc du an.

Khac gi so voi M1 goc (m1_hog_svm.py):
  1. 3 cua so thay vi 1: vuong 64x64, ngang 72x56, doc 56x72. Moi cua so mot LinearSVC rieng.
     Ga co canh dai / canh ngan trung vi 1,34, nen cua so vuong cat thua nhieu nen.
     Mau duong chon cua so theo ti le khung that (rong/cao > 1,14 -> ngang, < 1/1,14 -> doc).
  2. Tang cuong mau duong: lat ngang, lat doc, xoay 90 va 270 do (camera tu tren xuong, ga quay moi huong).
  3. Moi khoi HOG 16x16 them 5 so ngoai 36 so HOG:
     - do sang trung binh va do lech chuan cua khoi, sau khi chuan hoa theo ca anh
       (tru trung binh, chia do lech chuan cua anh) de anh sang hay toi deu cung thang;
     - mau HSV: S, S*cos(H), S*sin(H) trung binh. H la goc nen tach cos/sin; nhan S vi H nhieu o pixel gan xam.
  4. 3 vong khai thac mau am kho (HNM) thay vi 2.
  5. NMS IoU 0,4 thay vi 0,3 (chon tren mau val nho).

Ket qua tren mau nho (cung 80 anh train, 30 anh val; nguong chon tren chinh 30 anh do):
  M1 goc       MAE 113,4  MAPE 75,5%  P 0,212  R 0,171  mAP50 0,097
  ban nay      MAE  45,9  MAPE 43,5%  P 0,470  R 0,489  mAP50 0,428

Quy trinh (giong ca nhom, xem pipeline/README.md):
  # 1. Train tren train (1.076 anh), luu trong so ket_qua/trong_so/m1/m1_cai_tien.npz
  python pipeline/m1_cai_tien.py huan_luyen > ket_qua/m1_cai_tien_train.log 2>&1
  # 2. Du doan val, chon nguong dem tren val
  python pipeline/m1_cai_tien.py du_doan --ds val
  python pipeline/danh_gia.py chon_nguong --du_doan ket_qua/du_doan/m1_cai_tien_val.json --mo_hinh m1_cai_tien
  # 3. Test MOT LAN o cuoi, roi cham (E1 + E2)
  python pipeline/m1_cai_tien.py du_doan --ds test --danh_gia_cuoi
  python pipeline/danh_gia.py do --du_doan ket_qua/du_doan/m1_cai_tien_test.json --mo_hinh m1_cai_tien --nhom

Neu nhom chon ban nay lam M1 chinh: them --nhan chinh o buoc du_doan va dung --mo_hinh m1 khi cham
(se ghi de nguong cua M1 goc trong tham_so.json va file m1_chinh_*.json).

Bo nho: train toan bo can khoang 8-10 GB RAM (mau ~480.000 x ~2.000 chieu). Thieu RAM thi giam --so_duong.
"""
import argparse
import gc
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve
from skimage.feature import hog
from sklearn.svm import LinearSVC

import cau_hinh as C

SEED = 0
CELL = 8
# HOG giong M1 goc. feature_vector=False de quet ca anh bang tich chap.
THAM_SO_HOG = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                   block_norm="L2-Hys", transform_sqrt=True)
# Cua so (rong, cao)
CUA_SO = {"vuong": (64, 64), "ngang": (72, 56), "doc": (56, 72)}
DS_TP = list(CUA_SO)
NGUONG_TL = 1.14
LE = 1.1  # mau duong cat rong them 10% moi chieu; luc du doan thu khung lai (chia 1,1)
# Kim tu thap ti le giong M1 goc: 0,41..2,44, he so 1,25
DAY_TYLE = np.asarray([0.41 * (1.25 ** k) for k in range(9)], dtype=np.float32)
NGUONG_SCORE = -0.5  # chi giu khung diem SVM > -0,5 (nguong dem chon sau tren val)
IOU_NMS = 0.4
GIOI_HAN_TRUOC_NMS = 20000
SO_KENH = [36, 2, 3]  # moi khoi: 36 HOG + 2 do sang + 3 mau
THU_MUC_TRONG_SO = os.path.join(C.TRONG_SO, "m1")
SO_LUONG_MAC_DINH = max(1, min(8, os.cpu_count() or 1))


# ---------------- doc anh, dac trung ----------------
def doc_anh(anh):
    """Tra ve mang (H, W, 4): xam, S, S*cos(H), S*sin(H), gia tri float32."""
    im = anh if isinstance(anh, Image.Image) else Image.open(C.tuyet_doi(anh))
    im = im.convert("RGB")
    xam = np.asarray(im.convert("L"), np.float32) / 255
    hsv = np.asarray(im.convert("HSV"), np.float32) / 255
    goc, bh = hsv[..., 0] * 2 * np.pi, hsv[..., 1]
    return np.stack([xam, bh, bh * np.cos(goc), bh * np.sin(goc)], -1)


def chuan_anh(xam):
    # trung binh va do lech chuan do sang cua ca anh
    return float(xam.mean()), float(xam.std()) + 1e-6


def gop_khoi(m):
    # (so cell doc, so cell ngang, k) -> trung binh tren khoi 2x2 cell (buoc 1 cell), cung luoi voi khoi HOG
    return (m[:-1, :-1] + m[1:, :-1] + m[:-1, 1:] + m[1:, 1:]) / 4


def sang_khoi(xam, chuan):
    """Do sang trung binh va do lech chuan tung khoi -> (khoi doc, khoi ngang, 2)."""
    a = (xam - chuan[0]) / chuan[1]
    ncy, ncx = a.shape[0] // CELL, a.shape[1] // CELL
    a = a[:ncy * CELL, :ncx * CELL]
    tb = gop_khoi(a.reshape(ncy, CELL, ncx, CELL).mean((1, 3)))
    bp = gop_khoi((a * a).reshape(ncy, CELL, ncx, CELL).mean((1, 3)))
    return np.stack([tb, np.sqrt(np.maximum(bp - tb * tb, 0))], -1).astype(np.float32)


def mau_khoi(mau):
    """Trung binh 3 kenh mau tung khoi -> (khoi doc, khoi ngang, 3)."""
    ncy, ncx = mau.shape[0] // CELL, mau.shape[1] // CELL
    m = mau[:ncy * CELL, :ncx * CELL].reshape(ncy, CELL, ncx, CELL, -1).mean((1, 3))
    return gop_khoi(m).astype(np.float32)


def resize_xam(xam, rong, cao):
    # resize qua uint8 giong M1 goc
    im = Image.fromarray(np.clip(xam * 255, 0, 255).astype(np.uint8)).resize((rong, cao), Image.Resampling.BILINEAR)
    return np.asarray(im, np.float32) / 255


def resize_mau(mau, rong, cao):
    return np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(mau[..., i]), "F").resize(
        (rong, cao), Image.Resampling.BILINEAR), np.float32) for i in range(mau.shape[2])], -1)


def ban_do_dac_trung(xam, mau, chuan):
    """Ban do dac trung (khoi doc, khoi ngang, 41) cua mot anh da resize."""
    f = hog(xam, feature_vector=False, **THAM_SO_HOG)
    f = f.reshape(f.shape[0], f.shape[1], 36).astype(np.float32)
    return np.concatenate([f, sang_khoi(xam, chuan), mau_khoi(mau)], axis=2)


def dac_trung_mien(m, tp, chuan):
    """Vector dac trung cua mot mien (h, w, 4) sau khi resize ve cua so tp.
    Thu tu: [HOG het cac khoi] + [do sang het cac khoi] + [mau het cac khoi]."""
    rong, cao = CUA_SO[tp]
    f = ban_do_dac_trung(resize_xam(m[..., 0], rong, cao), resize_mau(m[..., 1:], rong, cao), chuan)
    dau = 0
    phan = []
    for k in SO_KENH:
        phan.append(f[:, :, dau:dau + k].ravel())
        dau += k
    return np.concatenate(phan)


# ---------------- tien ich khung ----------------
def no_rong(hop, k):
    cx, cy = (hop[0] + hop[2]) / 2, (hop[1] + hop[3]) / 2
    w, h = (hop[2] - hop[0]) * k, (hop[3] - hop[1]) * k
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def thu_khung(hop, k=LE):
    # cua so rong hon con ga 10% moi chieu -> thu lai ve dung co
    if len(hop) == 0:
        return hop
    cx, cy = (hop[:, 0] + hop[:, 2]) / 2, (hop[:, 1] + hop[:, 3]) / 2
    w, h = (hop[:, 2] - hop[:, 0]) / k, (hop[:, 3] - hop[:, 1]) / k
    return np.c_[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2].astype(np.float32)


def cat_mien(a, hop):
    H, W = a.shape[:2]
    x1, y1 = max(0, int(round(hop[0]))), max(0, int(round(hop[1])))
    x2, y2 = min(W, int(round(hop[2]))), min(H, int(round(hop[3])))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return a[y1:y2, x1:x2]


def chon_tp(rong, cao):
    r = rong / cao
    if r > NGUONG_TL:
        return "ngang"
    if r < 1 / NGUONG_TL:
        return "doc"
    return "vuong"


def bien_the(m):
    # ban goc, lat ngang, lat doc, xoay 90, xoay 270
    return [m, m[:, ::-1], m[::-1, :], np.rot90(m), np.rot90(m, 3)]


def nms(hop, diem, nguong):
    """Tra ve chi so cac khung giu lai."""
    thu_tu = np.argsort(diem)[::-1]
    x1, y1, x2, y2 = hop.T
    dt = (x2 - x1) * (y2 - y1)
    giu = []
    while len(thu_tu):
        i = thu_tu[0]
        giu.append(i)
        con = thu_tu[1:]
        ix = np.clip(np.minimum(x2[i], x2[con]) - np.maximum(x1[i], x1[con]), 0, None)
        iy = np.clip(np.minimum(y2[i], y2[con]) - np.maximum(y1[i], y1[con]), 0, None)
        giao = ix * iy
        thu_tu = con[giao / (dt[i] + dt[con] - giao + 1e-9) <= nguong]
    return np.asarray(giu, int)


# ---------------- quet cua so ----------------
def quet(a, mo_hinh, nguong_score):
    """Quet ca anh (H, W, 4) o moi ti le, moi cua so.
    Diem SVM = w . dac trung + b, tinh nhanh bang tich chap ban do dac trung voi w (fftconvolve).
    Tra ve khung CUA SO (chua thu), diem, chi so cua so; chua NMS, toi da 20.000 khung."""
    xam, mau = a[..., 0], a[..., 1:]
    H, W = xam.shape
    chuan = chuan_anh(xam)
    ds_hop, ds_diem, ds_tp = [], [], []
    for sc in DAY_TYLE:
        h2, w2 = int(round(H * float(sc))), int(round(W * float(sc)))
        f = ban_do_dac_trung(resize_xam(xam, w2, h2), resize_mau(mau, w2, h2), chuan)
        tx, ty = W / w2, H / h2
        for k, tp in enumerate(DS_TP):
            rong, cao = CUA_SO[tp]
            bx, by = rong // CELL - 1, cao // CELL - 1  # so khoi cua cua so
            if f.shape[0] < by or f.shape[1] < bx:
                continue
            w, b = mo_hinh[tp]
            # dua w ve dang (by, bx, 41) khop voi ban do dac trung
            phan, dau = [], 0
            for nk in SO_KENH:
                phan.append(w[dau:dau + by * bx * nk].reshape(by, bx, nk))
                dau += by * bx * nk
            w3 = np.concatenate(phan, axis=2)[::-1, ::-1, :]  # lat de fftconvolve thanh tuong quan
            m = np.full((f.shape[0] - by + 1, f.shape[1] - bx + 1), b, np.float32)
            for kenh in range(f.shape[2]):
                m += fftconvolve(f[:, :, kenh], w3[:, :, kenh], mode="valid")
            ys, xs = np.where(m > nguong_score)
            if len(ys) == 0:
                continue
            ds_hop.append(np.c_[np.clip(xs * CELL * tx, 0, W), np.clip(ys * CELL * ty, 0, H),
                                np.clip((xs * CELL + rong) * tx, 0, W), np.clip((ys * CELL + cao) * ty, 0, H)])
            ds_diem.append(m[ys, xs])
            ds_tp.append(np.full(len(ys), k))
    if not ds_hop:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
    hop = np.concatenate(ds_hop).astype(np.float32)
    diem = np.concatenate(ds_diem).astype(np.float32)
    tp = np.concatenate(ds_tp)
    if len(diem) > GIOI_HAN_TRUOC_NMS:
        top = np.argpartition(diem, -GIOI_HAN_TRUOC_NMS)[-GIOI_HAN_TRUOC_NMS:]
        hop, diem, tp = hop[top], diem[top], tp[top]
    return hop, diem, tp


def phat_hien(a, mo_hinh, nguong_score=NGUONG_SCORE):
    """Khung cuoi cung (pixel anh goc) va diem, sau khi thu khung va NMS."""
    hop_cs, diem, _ = quet(a, mo_hinh, nguong_score)
    if len(diem) == 0:
        return hop_cs, diem
    hop = thu_khung(hop_cs)
    giu = nms(hop, diem, IOU_NMS)
    return hop[giu], diem[giu]


# ---------------- tao mau, huan luyen ----------------
def _mau_mot_anh(ts):
    duong_dan, so_duong, ti_le_am, seed = ts
    rng = np.random.default_rng(seed)
    a = doc_anh(duong_dan)
    H, W = a.shape[:2]
    gt = C.doc_gt(duong_dan, W, H)
    chuan = chuan_anh(a[..., 0])
    out = {tp: [] for tp in DS_TP}
    # mau duong: toi da so_duong con moi anh, moi con 5 bien the
    n_duong = 0
    for i in rng.permutation(len(gt))[:so_duong]:
        m = cat_mien(a, no_rong(gt[i], LE))
        if m is None:
            continue
        for v in bien_the(m):
            tp = chon_tp(v.shape[1], v.shape[0])
            out[tp].append((dac_trung_mien(v, tp, chuan), 1))
            n_duong += 1
    # mau am ngau nhien: co lay theo co ga that, IoU < 0,1 voi moi khung that
    co = np.maximum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]) if len(gt) else np.zeros(0)
    co = co[co >= 4]
    can, thu = ti_le_am * n_duong, 0
    while can > 0 and thu < can * 30 and len(co):
        thu += 1
        tp = DS_TP[rng.integers(3)]
        rong, cao = CUA_SO[tp]
        s = float(rng.choice(co)) * LE
        w, h = s * rong / max(rong, cao), s * cao / max(rong, cao)
        if w > W or h > H:
            continue
        x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
        hop = np.array([[x, y, x + w, y + h]], np.float32)
        if len(gt) and C.iou(hop, gt).max() >= 0.1:
            continue
        m = cat_mien(a, hop[0])
        if m is None:
            continue
        out[tp].append((dac_trung_mien(m, tp, chuan), 0))
        can -= 1
    return out


def tao_mau(ds, so_duong, ti_le_am, so_luong):
    seeds = np.random.default_rng(SEED).integers(0, 2**31 - 1, size=len(ds))
    X = {tp: [] for tp in DS_TP}
    y = {tp: [] for tp in DS_TP}
    nv = [(anh, so_duong, ti_le_am, int(s)) for anh, s in zip(ds, seeds)]
    with ProcessPoolExecutor(so_luong) as pool:
        for i, out in enumerate(pool.map(_mau_mot_anh, nv, chunksize=4)):
            for tp in DS_TP:
                for f, n in out[tp]:
                    X[tp].append(f)
                    y[tp].append(n)
            if i % 100 == 0:
                print(f"  tao mau {i}/{len(ds)}", flush=True)
    for tp in DS_TP:
        X[tp] = np.asarray(X[tp], np.float32)
        y[tp] = np.asarray(y[tp], np.int32)
        gc.collect()
        print(f"  {tp}: {int(y[tp].sum())} duong, {int((y[tp] == 0).sum())} am, {X[tp].shape[1]} chieu", flush=True)
    return X, y


def fit(X, y, c):
    # moi cua so mot LinearSVC rieng; luu (w, b)
    mo_hinh = {}
    for tp in DS_TP:
        svm = LinearSVC(C=c, dual=False, max_iter=5000, random_state=SEED).fit(X[tp], y[tp])
        mo_hinh[tp] = (svm.coef_.ravel().astype(np.float32), float(svm.intercept_[0]))
        gc.collect()
    return mo_hinh


def _hnm_mot_anh(ts):
    """Mau am kho: khung diem > 0 (sau NMS 0,3) ma IoU < 0,2 voi moi khung that, toi da quota moi anh."""
    duong_dan, mo_hinh, quota = ts
    a = doc_anh(duong_dan)
    H, W = a.shape[:2]
    gt = C.doc_gt(duong_dan, W, H)
    chuan = chuan_anh(a[..., 0])
    out = {t: [] for t in DS_TP}
    hop_cs, diem, tp = quet(a, mo_hinh, 0.0)
    if len(diem) == 0:
        return out
    hop = thu_khung(hop_cs)
    giu = nms(hop, diem, 0.3)
    iou_max = C.iou(hop[giu], gt).max(axis=1) if len(gt) else np.zeros(len(giu))
    n = 0
    for i in giu[iou_max < 0.2]:
        m = cat_mien(a, hop_cs[i])
        if m is None:
            continue
        t = DS_TP[tp[i]]
        out[t].append(dac_trung_mien(m, t, chuan))
        n += 1
        if n >= quota:
            break
    return out


def luu_mo_hinh(f, mo_hinh):
    kv = {}
    for tp in DS_TP:
        kv[f"w_{tp}"], kv[f"b_{tp}"] = mo_hinh[tp][0], np.float32(mo_hinh[tp][1])
    np.savez_compressed(f, **kv)


def nap_mo_hinh(f):
    d = np.load(C.tuyet_doi(f))
    return {tp: (d[f"w_{tp}"].astype(np.float32), float(d[f"b_{tp}"])) for tp in DS_TP}


def huan_luyen(args):
    ds_train = C.doc_ds("train")
    os.makedirs(THU_MUC_TRONG_SO, exist_ok=True)
    dh = C.DongHo()
    print(f"Train M1 cai tien: {len(ds_train)} anh train | C={args.C} | workers={args.so_luong}", flush=True)

    # 1. Mau duong (co tang cuong) + mau am ngau nhien, fit lan dau
    X, y = tao_mau(ds_train, args.so_duong, args.ti_le_am, args.so_luong)
    print(f"Fit lan dau... ({dh()}s)", flush=True)
    mo_hinh = fit(X, y, args.C)

    # 2. Khai thac mau am kho, moi vong fit lai
    for v in range(args.so_vong_hnm):
        print(f"HNM vong {v + 1}/{args.so_vong_hnm} ({dh()}s)", flush=True)
        them = {t: [] for t in DS_TP}
        nv = [(anh, mo_hinh, args.quota_hnm) for anh in ds_train]
        with ProcessPoolExecutor(args.so_luong) as pool:
            for i, out in enumerate(pool.map(_hnm_mot_anh, nv, chunksize=2)):
                for t in DS_TP:
                    them[t] += out[t]
                if i % 100 == 0:
                    print(f"  HNM {i}/{len(ds_train)}", flush=True)
        for t in DS_TP:
            print(f"  {t}: +{len(them[t])} mau am kho", flush=True)
            if them[t]:
                X[t] = np.concatenate([X[t], np.asarray(them[t], np.float32)])
                y[t] = np.concatenate([y[t], np.zeros(len(them[t]), np.int32)])
        del them
        gc.collect()
        mo_hinh = fit(X, y, args.C)

    f = os.path.join(THU_MUC_TRONG_SO, "m1_cai_tien.npz")
    luu_mo_hinh(f, mo_hinh)
    print(f"Da luu mo hinh: {f} ({dh()}s)")
    C.ghi_tham_so("m1_cai_tien_train", C=args.C, trong_so=os.path.relpath(f, C.GOC).replace("\\", "/"),
                  ds_train="train", seed=SEED, cua_so={k: list(v) for k, v in CUA_SO.items()},
                  nguong_ti_le=NGUONG_TL, le=LE, hog=THAM_SO_HOG, dac_trung_khoi="HOG 36 + sang 2 + mau HSV 3",
                  so_duong=args.so_duong, ti_le_am=args.ti_le_am, so_vong_hnm=args.so_vong_hnm,
                  quota_hnm=args.quota_hnm, day_tyle=DAY_TYLE.tolist(), iou_nms=IOU_NMS,
                  nguong_score_loc=NGUONG_SCORE)


# ---------------- du doan ----------------
def _du_doan_mot_anh(ts):
    duong_dan, mo_hinh = ts
    hop, diem = phat_hien(doc_anh(duong_dan), mo_hinh)
    return duong_dan, hop, diem


def du_doan(args):
    if args.ds == "test" and not args.danh_gia_cuoi:
        raise SystemExit("Chi du doan test o lan danh gia cuoi (them --danh_gia_cuoi).")
    f_ts = args.trong_so or C.doc_tham_so().get("m1_cai_tien_train", {}).get("trong_so")
    if not f_ts:
        raise SystemExit("Chua co trong so. Chay huan_luyen truoc hoac truyen --trong_so.")
    mo_hinh = nap_mo_hinh(f_ts)
    ds = C.doc_ds(args.ds)
    kq, dh = {}, C.DongHo()
    with ProcessPoolExecutor(args.so_luong) as pool:
        for i, (anh, hop, diem) in enumerate(pool.map(_du_doan_mot_anh, [(k, mo_hinh) for k in ds], chunksize=2)):
            kq[anh] = (hop, diem)
            if i % 10 == 0:
                print(f"  {i}/{len(ds)} | {len(diem)} khung | {dh()}s", flush=True)
    C.luu_du_doan(C.ten_du_doan("m1", args.nhan, args.ds), kq, mo_hinh="m1", ds=args.ds,
                  trong_so=f_ts, min_score=NGUONG_SCORE, iou_nms=IOU_NMS)
    print(f"Hoan tat: {len(ds)} anh | {dh()}s")


# ---------------- ham cho demo.py (giong m1_hog_svm.py) ----------------
def tai_mo_hinh(trong_so=None):
    t = C.doc_tham_so().get("m1_cai_tien_train", {})
    f = trong_so or t.get("trong_so")
    if not f:
        raise FileNotFoundError("Chua co trong so M1 cai tien trong tham_so.json.")
    return nap_mo_hinh(f), {"trong_so": f, "iou_nms": IOU_NMS}


def du_doan_mot_anh(mo_hinh, anh, nguong_score=NGUONG_SCORE):
    """anh: PIL hoac duong dan -> (boxes Nx4, scores N) pixel anh goc."""
    return phat_hien(doc_anh(anh), mo_hinh, nguong_score)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="M1 cai tien: HOG + do sang + mau HSV, 3 cua so, LinearSVM")
    lenh = p.add_subparsers(dest="lenh", required=True)
    p1 = lenh.add_parser("huan_luyen", help="Train tren tap train")
    p1.add_argument("--C", type=float, default=0.001)
    p1.add_argument("--so_duong", type=int, default=30, help="so ga lay moi anh (moi con x5 bien the)")
    p1.add_argument("--ti_le_am", type=int, default=2, help="so mau am ngau nhien / mau duong")
    p1.add_argument("--so_vong_hnm", type=int, default=3)
    p1.add_argument("--quota_hnm", type=int, default=60, help="so mau am kho toi da moi anh moi vong")
    p1.add_argument("--so_luong", type=int, default=SO_LUONG_MAC_DINH)
    p1.set_defaults(func=huan_luyen)
    p2 = lenh.add_parser("du_doan", help="Du doan val, hoac test o lan danh gia cuoi")
    p2.add_argument("--ds", default="val", choices=["val", "test"])
    p2.add_argument("--trong_so")
    p2.add_argument("--nhan", default="cai_tien", help="nhan trong ten file du doan (dung 'chinh' neu lam M1 chinh)")
    p2.add_argument("--danh_gia_cuoi", action="store_true")
    p2.add_argument("--so_luong", type=int, default=SO_LUONG_MAC_DINH)
    p2.set_defaults(func=du_doan)
    a = p.parse_args()
    a.func(a)
