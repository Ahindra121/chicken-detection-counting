"""
M1 - HOG + LinearSVM cho bai toan dem ga trong PIO.
Chay lenh tu thu muc goc du an.

Su dung:
  huan_luyen --C 0.001|0.01|0.1 [--so_vong_hnm 2]
  du_doan --ds val
  du_doan --ds test --danh_gia_cuoi (chi danh gia cuoi)

Chi dung tap train de huan luyen va tap val de chon tham so/nguong.
Khong dung tap test truoc khi danh gia cuoi.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import os

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve
from skimage.feature import hog
from sklearn.svm import LinearSVC

import cau_hinh as C


SEED = 0
KICH_THUOC_MIEN = 64
KICH_THUOC_CELL = 8
THAM_SO_HOG = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                   block_norm="L2-Hys", transform_sqrt=True, feature_vector=True)
THAM_SO_HOG_MAP = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                       block_norm="L2-Hys", transform_sqrt=True, feature_vector=False)
THU_MUC_TRONG_SO = os.path.join(C.TRONG_SO, "m1")
# Ty le resize anh (he so 1,25, 0,41..2,44): cua so 64 px tuong ung ga 156..26 px tren anh goc.
DAY_TYLE = np.asarray([0.41 * (1.25 ** k) for k in range(9)], dtype=np.float32)
BUOC_QUET = 8
NGUONG_IOU_NMS = 0.30
NGUONG_SCORE = -0.5
GIOI_HAN_TRUOC_NMS = 20000
SO_LUONG_MAC_DINH = max(1, min(8, os.cpu_count() or 1))


def doc_anh_xam(anh_hoac_duong_dan):
    """Doc anh ve mang xam float32 trong doan [0, 1]."""
    if isinstance(anh_hoac_duong_dan, Image.Image):
        im = anh_hoac_duong_dan.convert("L")
    else:
        im = Image.open(C.tuyet_doi(anh_hoac_duong_dan)).convert("L")
    return np.asarray(im, dtype=np.float32) / 255.0


def vuong(hop, he_so=1.1):
    """Mo rong khung thanh o vuong quanh tam, canh = canh dai * 1,1."""
    cx = (hop[0] + hop[2]) / 2.0
    cy = (hop[1] + hop[3]) / 2.0
    nua_canh = max(hop[2] - hop[0], hop[3] - hop[1]) / 2.0 * he_so
    return [cx - nua_canh, cy - nua_canh, cx + nua_canh, cy + nua_canh]


def cat64(anh_xam, hop):
    """Cat khung tu mang anh xam [0, 1] va resize ve 64x64 (float32 [0, 1])."""
    x1, y1, x2, y2 = [int(round(v)) for v in hop]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(anh_xam.shape[1], x2), min(anh_xam.shape[0], y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    mien = Image.fromarray((anh_xam[y1:y2, x1:x2] * 255.0).astype(np.uint8)).resize(
        (KICH_THUOC_MIEN, KICH_THUOC_MIEN), Image.Resampling.BILINEAR
    )
    return np.asarray(mien, dtype=np.float32) / 255.0


def trich_dac_trung_hog(mien_anh):
    """Trich vector HOG 1764 chieu cho mien anh xam 64x64."""
    if isinstance(mien_anh, Image.Image):
        anh_mang = np.asarray(mien_anh.convert("L"), dtype=np.float32) / 255.0
    else:
        anh_mang = np.asarray(mien_anh, dtype=np.float32)
        if anh_mang.max() > 1.5:
            anh_mang = anh_mang / 255.0
    if anh_mang.shape != (KICH_THUOC_MIEN, KICH_THUOC_MIEN):
        anh_mang = np.asarray(
            Image.fromarray(np.clip(anh_mang * 255.0, 0, 255).astype(np.uint8)).resize(
                (KICH_THUOC_MIEN, KICH_THUOC_MIEN), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        ) / 255.0
    vec = hog(anh_mang, **THAM_SO_HOG)
    if vec.shape != (1764,):
        raise RuntimeError(f"HOG sai kich thuoc: {vec.shape}, can (1764,).")
    return vec.astype(np.float32, copy=False)


def tinh_iou_mot(hop, danh_sach_hop):
    danh_sach_hop = np.asarray(danh_sach_hop, dtype=np.float32).reshape(-1, 4)
    if len(danh_sach_hop) == 0:
        return np.zeros(0, dtype=np.float32)
    x1 = np.maximum(hop[0], danh_sach_hop[:, 0])
    y1 = np.maximum(hop[1], danh_sach_hop[:, 1])
    x2 = np.minimum(hop[2], danh_sach_hop[:, 2])
    y2 = np.minimum(hop[3], danh_sach_hop[:, 3])
    giao = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    dt1 = max(0.0, hop[2] - hop[0]) * max(0.0, hop[3] - hop[1])
    dt2 = np.maximum(0.0, danh_sach_hop[:, 2] - danh_sach_hop[:, 0]) * np.maximum(
        0.0, danh_sach_hop[:, 3] - danh_sach_hop[:, 1]
    )
    return giao / (dt1 + dt2 - giao + 1e-9)


def loc_nms(hop, diem, nguong=NGUONG_IOU_NMS, so_box_toi_da=None):
    """Non-Maximum Suppression; khong gioi han so box sau NMS neu so_box_toi_da la None."""
    if len(hop) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    thu_tu = np.argsort(diem)[::-1]
    giu_lai = []
    x1, y1, x2, y2 = hop.T
    dt = (x2 - x1) * (y2 - y1)
    while len(thu_tu):
        chi_so = thu_tu[0]
        giu_lai.append(chi_so)
        if so_box_toi_da is not None and len(giu_lai) >= so_box_toi_da:
            break
        if len(thu_tu) == 1:
            break
        con_lai = thu_tu[1:]
        ix = np.clip(np.minimum(x2[chi_so], x2[con_lai]) - np.maximum(x1[chi_so], x1[con_lai]), 0.0, None)
        iy = np.clip(np.minimum(y2[chi_so], y2[con_lai]) - np.maximum(y1[chi_so], y1[con_lai]), 0.0, None)
        giao = ix * iy
        iou = giao / (dt[chi_so] + dt[con_lai] - giao + 1e-9)
        thu_tu = con_lai[iou <= nguong]
    return hop[giu_lai], diem[giu_lai]


def _tao_mau_mot_anh(tham_so):
    """Tao mau duong (o vuong canh_dai * 1,1, toi da 40/anh, khong lat ngang) va mau am x3."""
    duong_dan, so_duong_toi_da, ti_le_am, seed_anh = tham_so
    rng = np.random.default_rng(seed_anh)
    g = doc_anh_xam(duong_dan)
    H, W = g.shape
    gt = C.doc_gt(duong_dan, W, H)
    dac_trung, nhan = [], []
    so_duong_tao = 0
    if len(gt):
        for i in rng.permutation(len(gt))[:so_duong_toi_da]:
            c = cat64(g, vuong(gt[i]))
            if c is not None:
                dac_trung.append(trich_dac_trung_hog(c))
                nhan.append(1)
                so_duong_tao += 1
    so_am_can = ti_le_am * so_duong_tao
    if so_am_can > 0 and len(gt):
        co = np.maximum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1])
        co = co[co >= 4]
        so_am_tao, thu = 0, 0
        gioi_han_thu = max(3000, so_am_can * 30)
        while so_am_tao < so_am_can and thu < gioi_han_thu and len(co):
            thu += 1
            s = float(rng.choice(co)) * 1.1
            if s < 4 or s > min(W, H):
                continue
            x = float(rng.uniform(0.0, max(W - s, 1e-6)))
            y = float(rng.uniform(0.0, max(H - s, 1e-6)))
            hop = np.array([x, y, x + s, y + s], dtype=np.float32)
            if np.max(tinh_iou_mot(hop, gt)) >= 0.1:
                continue
            c = cat64(g, hop)
            if c is not None:
                dac_trung.append(trich_dac_trung_hog(c))
                nhan.append(0)
                so_am_tao += 1
    if not dac_trung:
        return np.zeros((0, 1764), dtype=np.float32), np.zeros(0, dtype=np.int32)
    return np.asarray(dac_trung, dtype=np.float32), np.asarray(nhan, dtype=np.int32)


def tao_mau_huan_luyen(ds, so_duong_toi_da=40, ti_le_am=3, bo_sinh_ngau_nhien=None,
                       so_luong=SO_LUONG_MAC_DINH, dung_cache=True):
    """Tao mau khoi tao cho tap train (co cache + da tien trinh)."""
    bo_sinh_ngau_nhien = np.random.default_rng(SEED) if bo_sinh_ngau_nhien is None else bo_sinh_ngau_nhien
    file_cache = os.path.join(
        C.DU_LIEU, f"m1_mau_vuong_sqrt_n{len(ds)}_p{so_duong_toi_da}_r{ti_le_am}_s{SEED}.npz"
    )
    if dung_cache and os.path.isfile(file_cache):
        print(f"  Nap mau khoi tao tu cache: {file_cache}", flush=True)
        du_lieu = np.load(file_cache)
        return du_lieu["dac_trung"].astype(np.float32, copy=False), du_lieu["nhan"].astype(np.int32, copy=False)

    seeds = bo_sinh_ngau_nhien.integers(0, 2**31 - 1, size=len(ds))
    nhiem_vu = [(duong_dan, so_duong_toi_da, ti_le_am, int(seed_anh))
                for duong_dan, seed_anh in zip(ds, seeds)]
    ds_dt, ds_nhan = [], []
    tong_mau = 0
    if so_luong > 1 and len(nhiem_vu) > 1:
        with ProcessPoolExecutor(max_workers=so_luong) as pool:
            for chi_so, (dt_anh, nhan_anh) in enumerate(pool.map(_tao_mau_mot_anh, nhiem_vu, chunksize=8)):
                if len(nhan_anh):
                    ds_dt.append(dt_anh)
                    ds_nhan.append(nhan_anh)
                    tong_mau += len(nhan_anh)
                if chi_so % 100 == 0:
                    print(f"  Tao mau {chi_so}/{len(ds)} | {tong_mau} mau", flush=True)
    else:
        for chi_so, nv in enumerate(nhiem_vu):
            dt_anh, nhan_anh = _tao_mau_mot_anh(nv)
            if len(nhan_anh):
                ds_dt.append(dt_anh)
                ds_nhan.append(nhan_anh)
                tong_mau += len(nhan_anh)
            if chi_so % 100 == 0:
                print(f"  Tao mau {chi_so}/{len(ds)} | {tong_mau} mau", flush=True)

    if not ds_dt:
        raise RuntimeError("Khong tao duoc mau huan luyen.")
    dac_trung = np.concatenate(ds_dt, axis=0)
    nhan = np.concatenate(ds_nhan, axis=0)
    del ds_dt, ds_nhan
    if len(np.unique(nhan)) < 2:
        raise RuntimeError("Khong tao duoc ca mau duong va mau am de huan luyen.")
    if dung_cache:
        np.savez(file_cache, dac_trung=dac_trung, nhan=nhan)
        print(f"  Da luu cache mau khoi tao: {file_cache} ({len(nhan)} mau)", flush=True)
    return dac_trung, nhan


def phat_hien_tu_mang(anh_xam, w, bias, day_tyle=DAY_TYLE, nguong_score=NGUONG_SCORE):
    """Quet cua so 64x64 bang fftconvolve tren kim tu thap HOG, giu toi da 20.000 khung truoc NMS."""
    H, W = anh_xam.shape
    w3 = w.reshape(7, 7, 36).astype(np.float32, copy=False)
    w_flip = w3[::-1, ::-1, :]
    ds_hop, ds_diem = [], []
    anh_u8 = Image.fromarray(np.clip(anh_xam * 255.0, 0, 255).astype(np.uint8))
    for sc in day_tyle:
        sc = float(sc)
        h2, w2 = int(round(H * sc)), int(round(W * sc))
        if h2 < KICH_THUOC_MIEN or w2 < KICH_THUOC_MIEN:
            continue
        im = np.asarray(anh_u8.resize((w2, h2), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        f = hog(im, **THAM_SO_HOG_MAP)
        if f.shape[0] < 7 or f.shape[1] < 7:
            continue
        f = f.reshape(f.shape[0], f.shape[1], 36).astype(np.float32, copy=False)
        m = np.full((f.shape[0] - 6, f.shape[1] - 6), float(bias), dtype=np.float32)
        for k in range(36):
            m += fftconvolve(f[:, :, k], w_flip[:, :, k], mode="valid")
        if np.isfinite(nguong_score):
            ys, xs = np.where(m > nguong_score)
        else:
            ys, xs = np.indices(m.shape)
            ys, xs = ys.ravel(), xs.ravel()
        if len(ys) == 0:
            continue
        diem_t = m[ys, xs].astype(np.float32, copy=False)
        tx, ty = W / float(w2), H / float(h2)
        x1 = np.clip(xs * KICH_THUOC_CELL * tx, 0.0, W)
        y1 = np.clip(ys * KICH_THUOC_CELL * ty, 0.0, H)
        x2 = np.clip((xs * KICH_THUOC_CELL + KICH_THUOC_MIEN) * tx, 0.0, W)
        y2 = np.clip((ys * KICH_THUOC_CELL + KICH_THUOC_MIEN) * ty, 0.0, H)
        hop_t = np.column_stack([x1, y1, x2, y2]).astype(np.float32, copy=False)
        ds_hop.append(hop_t)
        ds_diem.append(diem_t)
    if not ds_hop:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    hop = np.concatenate(ds_hop, axis=0)
    diem = np.concatenate(ds_diem, axis=0)
    if len(diem) > GIOI_HAN_TRUOC_NMS:
        top = np.argpartition(diem, -GIOI_HAN_TRUOC_NMS)[-GIOI_HAN_TRUOC_NMS:]
        hop, diem = hop[top], diem[top]
    return loc_nms(hop, diem, NGUONG_IOU_NMS, so_box_toi_da=None)


def phat_hien_tren_anh(anh, mo_hinh, day_tyle=DAY_TYLE, buoc=BUOC_QUET, nguong_score=NGUONG_SCORE):
    """Phat hien ga tren 1 anh PIL, tra ve (boxes Nx4, scores N) theo pixel anh goc."""
    anh_xam = doc_anh_xam(anh)
    w = mo_hinh.coef_.ravel().astype(np.float32)
    b = float(mo_hinh.intercept_[0])
    return phat_hien_tu_mang(anh_xam, w, b, day_tyle=day_tyle, nguong_score=nguong_score)


def _khai_thac_hnm_mot_anh(tham_so):
    """Chay phat hien that sau NMS (diem > 0), loc IoU < 0,2 voi GT, lay toi da 60/anh roi cat64 tinh hog."""
    duong_dan, w, b, so_mau_toi_da_moi_anh = tham_so
    g = doc_anh_xam(duong_dan)
    H, W = g.shape
    gt = C.doc_gt(duong_dan, W, H)
    hop, diem = phat_hien_tu_mang(g, w, b, day_tyle=DAY_TYLE, nguong_score=0.0)
    if len(hop) == 0:
        return np.zeros((0, 1764), dtype=np.float32)
    iou_max = C.iou(hop, gt).max(axis=1) if len(gt) else np.zeros(len(hop), dtype=np.float32)
    hop_am = hop[iou_max < 0.2]
    mau_am = []
    for bb in hop_am:
        c = cat64(g, bb)
        if c is not None:
            mau_am.append(trich_dac_trung_hog(c))
            if len(mau_am) >= so_mau_toi_da_moi_anh:
                break
    if not mau_am:
        return np.zeros((0, 1764), dtype=np.float32)
    return np.asarray(mau_am, dtype=np.float32)


def khai_thac_mau_am_kho(ds_train, mo_hinh, dac_trung, nhan, so_vong=2, so_mau_toi_da_moi_anh=60,
                         so_luong=SO_LUONG_MAC_DINH):
    """Khai thac mau am kho 2 vong tu khung phat hien that sau NMS."""
    for vong in range(so_vong):
        print(f"HNM vong {vong + 1}/{so_vong}", flush=True)
        w = mo_hinh.coef_.ravel().astype(np.float32)
        b = float(mo_hinh.intercept_[0])
        nhiem_vu = [(duong_dan, w, b, so_mau_toi_da_moi_anh) for duong_dan in ds_train]
        danh_sach_mau_am_kho = []
        tong_kho = 0
        if so_luong > 1 and len(nhiem_vu) > 1:
            with ProcessPoolExecutor(max_workers=so_luong) as pool:
                for chi_so, mau_anh in enumerate(pool.map(_khai_thac_hnm_mot_anh, nhiem_vu, chunksize=8)):
                    if len(mau_anh):
                        danh_sach_mau_am_kho.append(mau_anh)
                        tong_kho += len(mau_anh)
                    if chi_so % 100 == 0:
                        print(f"  HNM anh {chi_so}/{len(ds_train)} | mau kho {tong_kho}", flush=True)
        else:
            for chi_so, nv in enumerate(nhiem_vu):
                mau_anh = _khai_thac_hnm_mot_anh(nv)
                if len(mau_anh):
                    danh_sach_mau_am_kho.append(mau_anh)
                    tong_kho += len(mau_anh)
                if chi_so % 100 == 0:
                    print(f"  HNM anh {chi_so}/{len(ds_train)} | mau kho {tong_kho}", flush=True)
        print(f"  Tong mau am kho vong {vong + 1}: {tong_kho}", flush=True)
        if danh_sach_mau_am_kho:
            mau_kho = np.concatenate(danh_sach_mau_am_kho, axis=0)
            del danh_sach_mau_am_kho
            dac_trung = np.concatenate([dac_trung, mau_kho], axis=0)
            nhan = np.concatenate([nhan, np.zeros(len(mau_kho), np.int32)])
            del mau_kho
            gc.collect()
            print(f"  Fit lai LinearSVC tren {len(nhan)} mau...", flush=True)
            mo_hinh.fit(dac_trung, nhan)
            gc.collect()
    return dac_trung, nhan


def _du_doan_mot_anh(tham_so):
    """Worker du doan cho 1 anh."""
    duong_dan_anh, w, b, nguong_score = tham_so
    anh_xam = doc_anh_xam(duong_dan_anh)
    hop, diem = phat_hien_tu_mang(anh_xam, w, b, day_tyle=DAY_TYLE, nguong_score=nguong_score)
    return duong_dan_anh, hop, diem


def huan_luyen(args):
    ds_train = C.doc_ds(args.ds_train)
    ds_val = C.doc_ds(args.ds_val)
    if set(ds_train) & set(ds_val):
        raise SystemExit("Danh sach train va val bi giao nhau; dung lai de kiem tra split.")
    if args.ds_train != "train" or args.ds_val != "val":
        raise SystemExit("M1 chi duoc train tren tap train va chon tham so tren tap val.")
    os.makedirs(THU_MUC_TRONG_SO, exist_ok=True)
    if args.so_duong_toi_da < 1 or args.ti_le_am < 1 or args.so_vong_hnm < 0 or args.quota_hnm_moi_anh < 1:
        raise SystemExit("Cac quota va so vong phai hop le (duong/am/quota >=1, HNM >=0).")
    dong_ho = C.DongHo()
    bo_sinh_ngau_nhien = np.random.default_rng(SEED)
    print(f"Train M1: {len(ds_train)} anh | val {len(ds_val)} | C={args.C} | workers={args.so_luong}", flush=True)
    dac_trung, nhan = tao_mau_huan_luyen(
        ds_train, args.so_duong_toi_da, args.ti_le_am, bo_sinh_ngau_nhien, so_luong=args.so_luong
    )
    mo_hinh = LinearSVC(C=args.C, dual=False, class_weight=None, max_iter=5000, random_state=SEED)
    print(f"Fit khoi tao tren {len(nhan)} mau... ({dong_ho()}s)", flush=True)
    mo_hinh.fit(dac_trung, nhan)
    gc.collect()
    if args.so_vong_hnm > 0:
        dac_trung, nhan = khai_thac_mau_am_kho(
            ds_train, mo_hinh, dac_trung, nhan,
            args.so_vong_hnm, args.quota_hnm_moi_anh, so_luong=args.so_luong
        )
    duong_dan_trong_so = os.path.join(THU_MUC_TRONG_SO, f"m1_C{args.C:g}.npz")
    np.savez_compressed(duong_dan_trong_so, coef=mo_hinh.coef_, intercept=mo_hinh.intercept_, C=args.C)
    print(f"Da luu mo hinh: {duong_dan_trong_so} ({dong_ho()}s)")
    C.ghi_tham_so("m1_train", C=args.C, trong_so=os.path.relpath(duong_dan_trong_so, C.GOC).replace("\\", "/"),
                   ds_train=args.ds_train, ds_val=args.ds_val, seed=SEED,
                   kich_thuoc_mien=KICH_THUOC_MIEN, so_duong_toi_da=args.so_duong_toi_da,
                   ti_le_am=args.ti_le_am, hog=THAM_SO_HOG,
                   so_vong_hnm=args.so_vong_hnm, quota_hnm_moi_anh=args.quota_hnm_moi_anh,
                   tyle_min=0.41, tyle_max=2.44, he_so_pyramid=1.25,
                   day_tyle=DAY_TYLE.tolist(), buoc_quet=BUOC_QUET,
                   iou_nms=NGUONG_IOU_NMS, nguong_score_loc=NGUONG_SCORE)


def nap_mo_hinh(duong_dan):
    du_lieu = np.load(C.tuyet_doi(duong_dan) if not os.path.isabs(duong_dan) else duong_dan)
    mo_hinh = LinearSVC()
    mo_hinh.coef_ = du_lieu["coef"]
    mo_hinh.intercept_ = du_lieu["intercept"]
    mo_hinh.classes_ = np.array([0, 1])
    mo_hinh.n_features_in_ = mo_hinh.coef_.shape[1]
    return mo_hinh


def tai_mo_hinh(trong_so=None):
    """Ham chuan cho demo.py: nap mo hinh M1 va tra ve (model, meta)."""
    tham_so = C.doc_tham_so().get("m1_train", {})
    duong_dan = trong_so or tham_so.get("trong_so")
    if not duong_dan:
        raise FileNotFoundError("Chua co trong so M1 trong tham_so.json hoac tham so trong_so.")
    mo_hinh = nap_mo_hinh(duong_dan)
    meta = {
        "trong_so": duong_dan,
        "buoc": int(tham_so.get("buoc_quet", BUOC_QUET)),
        "iou_nms": float(tham_so.get("iou_nms", NGUONG_IOU_NMS)),
    }
    return mo_hinh, meta


def du_doan_mot_anh(mo_hinh, anh, buoc=BUOC_QUET, nguong_score=NGUONG_SCORE):
    """Ham chuan cho demo.py: du doan 1 anh PIL, tra ve (boxes Nx4, scores N) theo pixel anh goc."""
    return phat_hien_tren_anh(anh, mo_hinh, buoc=buoc, nguong_score=nguong_score)


def du_doan(args):
    tham_so = C.doc_tham_so()
    duong_dan_trong_so = args.trong_so or tham_so.get("m1_train", {}).get("trong_so")
    if not duong_dan_trong_so:
        raise SystemExit("Chua co trong so M1. Hay chay huan_luyen truoc hoac truyen --trong_so.")
    mo_hinh = nap_mo_hinh(duong_dan_trong_so)
    ds = C.doc_ds(args.ds)
    if args.ds == "test" and not args.danh_gia_cuoi:
        raise SystemExit("Chi duoc du doan test khi co --danh_gia_cuoi (danh gia cuoi).")
    ket_qua, dong_ho = {}, C.DongHo()
    w = mo_hinh.coef_.ravel().astype(np.float32)
    b = float(mo_hinh.intercept_[0])
    nhiem_vu = [(duong_dan_anh, w, b, args.nguong_score) for duong_dan_anh in ds]
    if args.so_luong > 1 and len(nhiem_vu) > 1:
        with ProcessPoolExecutor(max_workers=args.so_luong) as pool:
            for chi_so, (duong_dan_anh, hop, diem) in enumerate(pool.map(_du_doan_mot_anh, nhiem_vu, chunksize=4)):
                ket_qua[duong_dan_anh] = (hop, diem)
                if chi_so % 10 == 0:
                    print(f"  {chi_so}/{len(ds)} | {len(diem)} box | {dong_ho()} giay", flush=True)
    else:
        for chi_so, nv in enumerate(nhiem_vu):
            duong_dan_anh, hop, diem = _du_doan_mot_anh(nv)
            ket_qua[duong_dan_anh] = (hop, diem)
            if chi_so % 10 == 0:
                print(f"  {chi_so}/{len(ds)} | {len(diem)} box | {dong_ho()} giay", flush=True)
    C.luu_du_doan(C.ten_du_doan("m1", args.nhan, args.ds), ket_qua,
                  mo_hinh="m1", ds=args.ds, trong_so=duong_dan_trong_so,
                  min_score=args.nguong_score, step=args.buoc)
    print(f"Hoan tat: {len(ds)} anh | {dong_ho()} giay")


if __name__ == "__main__":
    bo_parser = argparse.ArgumentParser(description="M1 HOG + LinearSVM cho bai toan dem ga PIO")
    cac_lenh = bo_parser.add_subparsers(dest="lenh", required=True)
    parser_huan_luyen = cac_lenh.add_parser("huan_luyen", help="Huan luyen M1")
    parser_huan_luyen.add_argument("--ds_train", default="train")
    parser_huan_luyen.add_argument("--ds_val", default="val")
    parser_huan_luyen.add_argument("--C", type=float, default=0.01, choices=[0.001, 0.01, 0.1])
    parser_huan_luyen.add_argument("--so_duong_toi_da", type=int, default=40)
    parser_huan_luyen.add_argument("--ti_le_am", type=int, default=3)
    parser_huan_luyen.add_argument("--so_vong_hnm", type=int, default=2)
    parser_huan_luyen.add_argument("--quota_hnm_moi_anh", type=int, default=60)
    parser_huan_luyen.add_argument("--so_luong", type=int, default=SO_LUONG_MAC_DINH)
    parser_huan_luyen.set_defaults(func=huan_luyen)

    parser_du_doan = cac_lenh.add_parser("du_doan", help="Du doan tren val hoac test cuoi")
    parser_du_doan.add_argument("--ds", default="val")
    parser_du_doan.add_argument("--trong_so")
    parser_du_doan.add_argument("--nhan", default="chinh")
    parser_du_doan.add_argument("--danh_gia_cuoi", action="store_true", help="Cho phep du doan test o lan danh gia cuoi")
    parser_du_doan.add_argument("--buoc", type=int, default=BUOC_QUET)
    parser_du_doan.add_argument("--nguong_score", type=float, default=NGUONG_SCORE)
    parser_du_doan.add_argument("--so_luong", type=int, default=SO_LUONG_MAC_DINH)
    parser_du_doan.set_defaults(func=du_doan)

    args = bo_parser.parse_args()
    args.func(args)
