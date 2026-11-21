"""
M1 - HOG + LinearSVM cho bai toan phat hien ga trong PIO (Bai 1).
Chay lenh tu thu muc goc CV_chicken.

Su dung:
  huan_luyen --C 0.001|0.01|0.1 [--so_vong_hnm 2]
  du_doan --ds goi_y_val
  du_doan --ds pio_test --danh_gia_cuoi (chi danh gia cuoi)

Chi dung goi_y_train_con de huan luyen va goi_y_val de chon tham so/nguong.
Khong dung pio_test truoc khi danh gia cuoi.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from skimage.feature import hog
from sklearn.svm import LinearSVC

import cau_hinh as C


# Muc dich: Khai bao cac tham so va quy uoc cua M1.
# Dau vao: Khong.
# Dau ra: Cac hang so dung trong toan bo M1.

SEED = 42
KICH_THUOC_MIEN = 64
KICH_THUOC_CELL = 8
SO_BLOCK_MIEN = KICH_THUOC_MIEN // KICH_THUOC_CELL - 1  # 7x7 block cho mien 64x64
THAM_SO_HOG = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                   block_norm="L2-Hys", feature_vector=True)
THAM_SO_HOG_MAP = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                       block_norm="L2-Hys", feature_vector=False)
THU_MUC_TRONG_SO = os.path.join(C.TRONG_SO, "m1")
DAY_TYLE = np.asarray([0.41 * (1.25 ** k) for k in range(9)], dtype=np.float32)
BUOC_QUET = 8
NGUONG_IOU_NMS = 0.30
NGUONG_SCORE = -np.inf
GIOI_HAN_CANDIDATE = 200000
SO_LUONG_MAC_DINH = max(1, min(8, os.cpu_count() or 1))


# Muc dich: Trich vector HOG cho mien anh xam 64x64.
# Dau vao: mien_anh - anh PIL hoac mang anh.
# Dau ra: Vector dac trung HOG 1764 chieu.

def trich_dac_trung_hog(mien_anh):
    anh_mang = np.asarray(mien_anh.convert("L") if isinstance(mien_anh, Image.Image) else mien_anh)
    if anh_mang.shape != (KICH_THUOC_MIEN, KICH_THUOC_MIEN):
        anh_mang = np.asarray(Image.fromarray(anh_mang).resize(
            (KICH_THUOC_MIEN, KICH_THUOC_MIEN), Image.Resampling.BILINEAR))
    vec = hog(anh_mang, **THAM_SO_HOG)
    if vec.shape != (1764,):
        raise RuntimeError(f"HOG sai kich thuoc: {vec.shape}, can (1764,).")
    return vec


# Muc dich: Cat box nhan va dua ve kich thuoc mien anh chuan.
# Dau vao: anh - anh PIL; hop - box xyxy; kich_thuoc - kich thuoc dau ra.
# Dau ra: Mien anh da cat va resize, hoac None neu box khong hop le.

def cat_mien_anh(anh, hop, kich_thuoc=KICH_THUOC_MIEN):
    x1, y1, x2, y2 = map(int, hop)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(anh.width, x2), min(anh.height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return anh.crop((x1, y1, x2, y2)).resize((kich_thuoc, kich_thuoc), Image.Resampling.BILINEAR)


# Muc dich: Tinh IoU cua mot box voi danh sach box.
# Dau vao: hop - box xyxy; danh_sach_hop - mang box xyxy.
# Dau ra: Mang IoU.

def tinh_iou_mot(hop, danh_sach_hop):
    danh_sach_hop = np.asarray(danh_sach_hop, dtype=np.float32).reshape(-1, 4)
    if len(danh_sach_hop) == 0:
        return np.zeros(0, dtype=np.float32)
    x1 = np.maximum(hop[0], danh_sach_hop[:, 0])
    y1 = np.maximum(hop[1], danh_sach_hop[:, 1])
    x2 = np.minimum(hop[2], danh_sach_hop[:, 2])
    y2 = np.minimum(hop[3], danh_sach_hop[:, 3])
    dien_tich_giao = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    dien_tich_hop = max(0, hop[2] - hop[0]) * max(0, hop[3] - hop[1])
    dien_tich_hop_khac = np.maximum(0, danh_sach_hop[:, 2] - danh_sach_hop[:, 0]) * np.maximum(
        0, danh_sach_hop[:, 3] - danh_sach_hop[:, 1])
    return dien_tich_giao / (dien_tich_hop + dien_tich_hop_khac - dien_tich_giao + 1e-9)


def _tao_mau_mot_anh(tham_so):
    """Worker tao mau duong + am cho 1 anh (dung cho da tien trinh)."""
    duong_dan, so_duong_toi_da, ti_le_am, seed_anh = tham_so
    rng = np.random.default_rng(seed_anh)
    dac_trung, nhan = [], []
    anh = Image.open(C.tuyet_doi(duong_dan)).convert("L")
    nhan_goc = C.doc_gt(duong_dan, *anh.size)
    so_duong = min(len(nhan_goc), so_duong_toi_da)
    so_mau_duong_da_tao = 0
    if so_duong:
        for chi_so_hop in rng.permutation(len(nhan_goc))[:so_duong]:
            mien_anh = cat_mien_anh(anh, nhan_goc[chi_so_hop])
            if mien_anh is not None:
                dac_trung.append(trich_dac_trung_hog(mien_anh)); nhan.append(1)
                mien_anh_lat = mien_anh.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                dac_trung.append(trich_dac_trung_hog(mien_anh_lat)); nhan.append(1)
                so_mau_duong_da_tao += 2
    so_mau_am_can = ti_le_am * so_mau_duong_da_tao
    so_lan_thu, so_mau_am_da_lay = 0, 0
    kich_thuoc_am = [max(24, int(round(KICH_THUOC_MIEN * float(t)))) for t in DAY_TYLE]
    kich_thuoc_am = [k for k in kich_thuoc_am if k <= min(anh.width, anh.height)]
    while so_mau_am_da_lay < so_mau_am_can and so_lan_thu < max(100, so_mau_am_can * 40):
        so_lan_thu += 1
        if not kich_thuoc_am:
            break
        kt = kich_thuoc_am[int(rng.integers(0, len(kich_thuoc_am)))]
        x1 = int(rng.integers(0, anh.width - kt + 1))
        y1 = int(rng.integers(0, anh.height - kt + 1))
        hop = np.array([x1, y1, x1 + kt, y1 + kt], dtype=np.float32)
        if len(nhan_goc) and np.max(tinh_iou_mot(hop, nhan_goc)) >= 0.1:
            continue
        mien_anh = anh.crop((x1, y1, x1 + kt, y1 + kt))
        if kt != KICH_THUOC_MIEN:
            mien_anh = mien_anh.resize((KICH_THUOC_MIEN, KICH_THUOC_MIEN), Image.Resampling.BILINEAR)
        dac_trung.append(trich_dac_trung_hog(mien_anh)); nhan.append(0)
        so_mau_am_da_lay += 1
    if not dac_trung:
        return np.zeros((0, 1764), dtype=np.float32), np.zeros(0, dtype=np.int32)
    return np.asarray(dac_trung, dtype=np.float32), np.asarray(nhan, dtype=np.int32)


# Muc dich: Tao mau duong va mau am tu tap train (co cache + da tien trinh).
# Dau vao: ds - danh sach anh; so_duong_toi_da - gioi han mau duong/anh;
#          ti_le_am - so mau am tren mau duong; bo_sinh_ngau_nhien.
# Dau ra: Mang dac trung va mang nhan.

def tao_mau_huan_luyen(ds, so_duong_toi_da=20, ti_le_am=3, bo_sinh_ngau_nhien=None,
                       so_luong=SO_LUONG_MAC_DINH, dung_cache=True):
    bo_sinh_ngau_nhien = np.random.default_rng(SEED) if bo_sinh_ngau_nhien is None else bo_sinh_ngau_nhien
    file_cache = os.path.join(
        C.DU_LIEU, f"m1_mau_khoi_tao_ms_n{len(ds)}_p{so_duong_toi_da}_r{ti_le_am}_s{SEED}.npz"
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
        raise RuntimeError("Khong tao duoc ca mau duong va mau am de huan luyen.")
    dac_trung = np.concatenate(ds_dt, axis=0)
    nhan = np.concatenate(ds_nhan, axis=0)
    del ds_dt, ds_nhan
    if len(np.unique(nhan)) < 2:
        raise RuntimeError("Khong tao duoc ca mau duong va mau am de huan luyen.")
    if dung_cache:
        np.savez(file_cache, dac_trung=dac_trung, nhan=nhan)
        print(f"  Da luu cache mau khoi tao: {file_cache} ({len(nhan)} mau)", flush=True)
    return dac_trung, nhan


def _quet_mot_tyle(anh_xam, rong_goc, cao_goc, tyle, buoc, gioi_han_moi_tyle):
    """Tinh HOG map 1 lan cho moi muc pyramid roi trich cua so bang sliding_window_view."""
    kich_thuoc_cua_so = max(24, int(round(KICH_THUOC_MIEN * float(tyle))))
    if kich_thuoc_cua_so > min(rong_goc, cao_goc):
        return None, None
    rong_moi = max(KICH_THUOC_MIEN, int(round(rong_goc * KICH_THUOC_MIEN / kich_thuoc_cua_so)))
    cao_moi = max(KICH_THUOC_MIEN, int(round(cao_goc * KICH_THUOC_MIEN / kich_thuoc_cua_so)))
    anh_pyramid = np.asarray(anh_xam.resize((rong_moi, cao_moi), Image.Resampling.BILINEAR))
    hog_map = hog(anh_pyramid, **THAM_SO_HOG_MAP)
    so_o_y = hog_map.shape[0] - SO_BLOCK_MIEN + 1
    so_o_x = hog_map.shape[1] - SO_BLOCK_MIEN + 1
    if so_o_y <= 0 or so_o_x <= 0:
        return None, None

    buoc_cell = max(1, int(round(buoc * KICH_THUOC_MIEN / (kich_thuoc_cua_so * KICH_THUOC_CELL))))
    vi_tri_y = np.arange(0, so_o_y, buoc_cell, dtype=np.int64)
    vi_tri_x = np.arange(0, so_o_x, buoc_cell, dtype=np.int64)
    if len(vi_tri_x) == 0 or len(vi_tri_y) == 0:
        return None, None

    if gioi_han_moi_tyle and len(vi_tri_x) * len(vi_tri_y) > gioi_han_moi_tyle:
        tong_x, tong_y = len(vi_tri_x), len(vi_tri_y)
        so_hang = max(1, int(round(np.sqrt(gioi_han_moi_tyle * tong_y / max(tong_x, 1)))))
        so_cot = max(1, int(np.ceil(gioi_han_moi_tyle / so_hang)))
        vi_tri_y = vi_tri_y[np.linspace(0, tong_y - 1, min(so_hang, tong_y), dtype=np.int64)]
        vi_tri_x = vi_tri_x[np.linspace(0, tong_x - 1, min(so_cot, tong_x), dtype=np.int64)]

    gy, gx = np.meshgrid(vi_tri_y, vi_tri_x, indexing="ij")
    gy = gy.ravel()
    gx = gx.ravel()
    if gioi_han_moi_tyle and len(gy) > gioi_han_moi_tyle:
        chon = np.linspace(0, len(gy) - 1, gioi_han_moi_tyle, dtype=np.int64)
        gy, gx = gy[chon], gx[chon]

    cua_so = sliding_window_view(hog_map, (SO_BLOCK_MIEN, SO_BLOCK_MIEN), axis=(0, 1))
    dac_trung = cua_so[gy, gx].transpose(0, 4, 5, 1, 2, 3).reshape(len(gy), 1764).astype(np.float32, copy=False)

    tyle_x, tyle_y = rong_goc / rong_moi, cao_goc / cao_moi
    px = gx * KICH_THUOC_CELL
    py = gy * KICH_THUOC_CELL
    hop = np.column_stack([
        px * tyle_x, py * tyle_y,
        (px + KICH_THUOC_MIEN) * tyle_x, (py + KICH_THUOC_MIEN) * tyle_y,
    ]).astype(np.float32, copy=False)
    return hop, dac_trung


# Muc dich: Quet cua so tren pyramid va quy box ve toa do anh goc.
# Dau vao: anh; day_tyle; buoc; gioi_han - gioi han candidate tong.
# Dau ra: Mang box va mang vector HOG.

def quet_candidate(anh, day_tyle=DAY_TYLE, buoc=BUOC_QUET, gioi_han=GIOI_HAN_CANDIDATE):
    """Quet window phan bo deu tren khong gian anh bang HOG map day dac."""
    danh_sach_hop, danh_sach_dac_trung = [], []
    anh_xam = anh.convert("L")
    day_tyle = list(day_tyle)
    gioi_han_moi_tyle = None if not gioi_han else max(1, int(np.ceil(gioi_han / max(len(day_tyle), 1))))
    for tyle in day_tyle:
        hop, dac_trung = _quet_mot_tyle(anh_xam, anh.width, anh.height, tyle, buoc, gioi_han_moi_tyle)
        if hop is not None and len(hop):
            danh_sach_hop.append(hop)
            danh_sach_dac_trung.append(dac_trung)
    if not danh_sach_hop:
        return np.zeros((0, 4), np.float32), np.zeros((0, 1764), np.float32)
    return np.concatenate(danh_sach_hop, axis=0), np.concatenate(danh_sach_dac_trung, axis=0)


def _khai_thac_hnm_mot_anh(tham_so):
    """Worker quet hard negative cho 1 anh, chi tra ve cac mau am kho (diem > -1.0)."""
    duong_dan, w, b, so_mau_toi_da_moi_anh = tham_so
    anh = Image.open(C.tuyet_doi(duong_dan)).convert("L")
    nhan_goc = C.doc_gt(duong_dan, *anh.size)
    hop, dac_trung_quet = quet_candidate(
        anh, day_tyle=DAY_TYLE, buoc=16, gioi_han=so_mau_toi_da_moi_anh * 180
    )
    if len(dac_trung_quet) == 0:
        return np.zeros((0, 1764), dtype=np.float32)
    diem = dac_trung_quet @ w + b
    # Chi lay cac cua so vi pham hoac sat bien margin (hard negatives thuc su).
    chi_so_kho = np.flatnonzero(diem > -1.0)
    if len(chi_so_kho) == 0:
        return np.zeros((0, 1764), dtype=np.float32)
    chi_so_sap_xep = chi_so_kho[np.argsort(diem[chi_so_kho])[::-1]]
    mau_am_anh = []
    hop_am_da_chon = []
    for chi_so_candidate in chi_so_sap_xep:
        hop_ung_vien = hop[chi_so_candidate]
        if len(nhan_goc) and np.max(tinh_iou_mot(hop_ung_vien, nhan_goc)) >= 0.1:
            continue
        if hop_am_da_chon and np.max(tinh_iou_mot(hop_ung_vien, np.asarray(hop_am_da_chon))) >= 0.5:
            continue
        hop_am_da_chon.append(hop_ung_vien)
        mau_am_anh.append(dac_trung_quet[chi_so_candidate])
        if len(mau_am_anh) >= so_mau_toi_da_moi_anh:
            break
    if not mau_am_anh:
        return np.zeros((0, 1764), dtype=np.float32)
    return np.asarray(mau_am_anh, dtype=np.float32)


# Muc dich: Khai thac mau am kho tu tap train qua cac vong quet.
# Dau vao: ds_train; mo_hinh; dac_trung; nhan; so_vong; quota/anh.
# Dau ra: Dac trung va nhan sau khi bo sung hard negative.

def khai_thac_mau_am_kho(ds_train, mo_hinh, dac_trung, nhan, so_vong=2, so_mau_toi_da_moi_anh=50,
                         so_luong=SO_LUONG_MAC_DINH):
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
                    if chi_so % 200 == 0:
                        print(f"  HNM anh {chi_so}/{len(ds_train)} | mau kho {tong_kho}", flush=True)
        else:
            for chi_so, nv in enumerate(nhiem_vu):
                mau_anh = _khai_thac_hnm_mot_anh(nv)
                if len(mau_anh):
                    danh_sach_mau_am_kho.append(mau_anh)
                    tong_kho += len(mau_anh)
                if chi_so % 200 == 0:
                    print(f"  HNM anh {chi_so}/{len(ds_train)} | mau kho {tong_kho}", flush=True)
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


# Muc dich: Thuc hien Non-Maximum Suppression.
# Dau vao: hop; diem; nguong IoU; so box toi da.
# Dau ra: Box va diem sau NMS.

def loc_nms(hop, diem, nguong=NGUONG_IOU_NMS, so_box_toi_da=C.MAX_DET):
    if len(hop) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    thu_tu = np.argsort(diem)[::-1]
    giu_lai = []
    while len(thu_tu) and len(giu_lai) < so_box_toi_da:
        chi_so = thu_tu[0]
        giu_lai.append(chi_so)
        if len(thu_tu) == 1:
            break
        giao_dien = tinh_iou_mot(hop[chi_so], hop[thu_tu[1:]])
        thu_tu = thu_tu[1:][giao_dien <= nguong]
    return hop[giu_lai], diem[giu_lai]


# Muc dich: Phat hien ga trong mot anh, khong loc nguong dem mac dinh.
# Dau vao: anh; mo_hinh; day_tyle; buoc; nguong_score.
# Dau ra: Box va score sau NMS.

def phat_hien_tren_anh(anh, mo_hinh, day_tyle=DAY_TYLE, buoc=BUOC_QUET, nguong_score=NGUONG_SCORE):
    anh_xam = anh.convert("L")
    w = mo_hinh.coef_.ravel().astype(np.float32)
    b = float(mo_hinh.intercept_[0])
    day_tyle = list(day_tyle)
    gioi_han_moi_tyle = max(1, int(np.ceil(GIOI_HAN_CANDIDATE / max(len(day_tyle), 1))))
    ds_hop, ds_diem = [], []
    for tyle in day_tyle:
        hop_t, dt_t = _quet_mot_tyle(anh_xam, anh.width, anh.height, tyle, buoc, gioi_han_moi_tyle)
        if hop_t is None or len(hop_t) == 0:
            continue
        diem_t = (dt_t @ w + b).astype(np.float32, copy=False)
        if np.isfinite(nguong_score):
            giu_lai = diem_t >= nguong_score
            hop_t, diem_t = hop_t[giu_lai], diem_t[giu_lai]
        if len(diem_t) > C.MAX_DET * 2:
            top = np.argpartition(diem_t, -C.MAX_DET * 2)[-C.MAX_DET * 2:]
            hop_t, diem_t = hop_t[top], diem_t[top]
        if len(diem_t):
            ds_hop.append(hop_t)
            ds_diem.append(diem_t)
    if not ds_hop:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    hop = np.concatenate(ds_hop, axis=0)
    diem = np.concatenate(ds_diem, axis=0)
    return loc_nms(hop, diem, NGUONG_IOU_NMS, C.MAX_DET)


def _du_doan_mot_anh(tham_so):
    """Worker du doan cho 1 anh."""
    duong_dan_anh, w, b, buoc, nguong_score = tham_so
    mo_hinh = LinearSVC()
    mo_hinh.coef_ = w.reshape(1, -1)
    mo_hinh.intercept_ = np.array([b], dtype=np.float32)
    anh = Image.open(C.tuyet_doi(duong_dan_anh)).convert("L")
    hop, diem = phat_hien_tren_anh(anh, mo_hinh, buoc=buoc, nguong_score=nguong_score)
    return duong_dan_anh, hop, diem


# Muc dich: Huan luyen M1 va luu trong so.
# Dau vao: args - tham so dong lenh.
# Dau ra: File trong so va ghi tham so training.

def huan_luyen(args):
    ds_train = C.doc_ds(args.ds_train)
    ds_val = C.doc_ds(args.ds_val)
    if set(ds_train) & set(ds_val):
        raise SystemExit("Danh sach train va val bi giao nhau; dung lai de kiem tra split.")
    if args.ds_train != "goi_y_train_con" or args.ds_val != "goi_y_val":
        raise SystemExit("M1 bai 1 chi duoc train tren goi_y_train_con va chon tham so tren goi_y_val.")
    C.kiem_tra_da_don(ds_train)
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
    # Giu khoa metadata m1_train de pipeline chung co the truy cap.
    C.ghi_tham_so("m1_train", C=args.C, trong_so=os.path.relpath(duong_dan_trong_so, C.GOC).replace("\\", "/"),
                   ds_train=args.ds_train, ds_val=args.ds_val, kich_thuoc_mien=KICH_THUOC_MIEN,
                   hog=THAM_SO_HOG, so_vong_hnm=args.so_vong_hnm,
                   tyle_min=0.41, tyle_max=2.44, he_so_pyramid=1.25,
                   day_tyle=DAY_TYLE.tolist(), buoc_quet=BUOC_QUET, iou_nms=NGUONG_IOU_NMS)


# Muc dich: Nap LinearSVC tu file NPZ.
# Dau vao: duong_dan - duong dan file trong so.
# Dau ra: Mo hinh LinearSVC da nap trong so.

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
        "buoc": int(tham_so.get("buoc_quet", tham_so.get("buoc_quyet", BUOC_QUET))),
        "iou_nms": float(tham_so.get("iou_nms", NGUONG_IOU_NMS)),
    }
    return mo_hinh, meta


def du_doan_mot_anh(mo_hinh, anh, buoc=BUOC_QUET, nguong_score=NGUONG_SCORE):
    """Ham chuan cho demo.py: du doan 1 anh PIL, tra ve (boxes Nx4, scores N) theo pixel anh goc."""
    return phat_hien_tren_anh(anh, mo_hinh, buoc=buoc, nguong_score=nguong_score)


# Muc dich: Tao du doan cho tap validation hoac test cuoi.
# Dau vao: args - tham so dong lenh.
# Dau ra: File du doan theo dinh dang pipeline chung.

def du_doan(args):
    tham_so = C.doc_tham_so()
    duong_dan_trong_so = args.trong_so or tham_so.get("m1_train", {}).get("trong_so")
    if not duong_dan_trong_so:
        raise SystemExit("Chua co trong so M1. Hay chay huan_luyen truoc hoac truyen --trong_so.")
    mo_hinh = nap_mo_hinh(duong_dan_trong_so)
    ds = C.doc_ds(args.ds)
    if args.ds == "pio_test" and not args.danh_gia_cuoi:
        raise SystemExit("Chi duoc du doan pio_test khi co --danh_gia_cuoi (danh gia cuoi).")
    ket_qua, dong_ho = {}, C.DongHo()
    w = mo_hinh.coef_.ravel().astype(np.float32)
    b = float(mo_hinh.intercept_[0])
    nhiem_vu = [(duong_dan_anh, w, b, args.buoc, args.nguong_score) for duong_dan_anh in ds]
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
    thoi_gian_moi_anh = dong_ho() / max(len(ds), 1)
    C.luu_du_doan(C.ten_du_doan("m1", args.nhan, args.ds), ket_qua,
                  mo_hinh="m1", ds=args.ds, trong_so=duong_dan_trong_so,
                  giay_moi_anh=thoi_gian_moi_anh, min_score=args.nguong_score, step=args.buoc)
    print(f"Hoan tat: {len(ds)} anh | {thoi_gian_moi_anh:.2f} giay/anh")


if __name__ == "__main__":
    bo_parser = argparse.ArgumentParser(description="M1 HOG + LinearSVM cho phat hien ga PIO")
    cac_lenh = bo_parser.add_subparsers(dest="lenh", required=True)
    parser_huan_luyen = cac_lenh.add_parser("huan_luyen", help="Huan luyen M1")
    parser_huan_luyen.add_argument("--ds_train", default="goi_y_train_con")
    parser_huan_luyen.add_argument("--ds_val", default="goi_y_val")
    parser_huan_luyen.add_argument("--C", type=float, default=0.01, choices=[0.001, 0.01, 0.1])
    parser_huan_luyen.add_argument("--so_duong_toi_da", type=int, default=20)
    parser_huan_luyen.add_argument("--ti_le_am", type=int, default=3)
    parser_huan_luyen.add_argument("--so_vong_hnm", type=int, default=2)
    parser_huan_luyen.add_argument("--quota_hnm_moi_anh", type=int, default=15)
    parser_huan_luyen.add_argument("--so_luong", type=int, default=SO_LUONG_MAC_DINH)
    parser_huan_luyen.set_defaults(func=huan_luyen)

    parser_du_doan = cac_lenh.add_parser("du_doan", help="Du doan tren val hoac test cuoi")
    parser_du_doan.add_argument("--ds", default="goi_y_val")
    parser_du_doan.add_argument("--trong_so")
    parser_du_doan.add_argument("--nhan", default="chinh")
    parser_du_doan.add_argument("--danh_gia_cuoi", action="store_true", help="Cho phep du doan pio_test o lan danh gia cuoi")
    parser_du_doan.add_argument("--buoc", type=int, default=BUOC_QUET)
    parser_du_doan.add_argument("--nguong_score", type=float, default=NGUONG_SCORE)
    parser_du_doan.add_argument("--so_luong", type=int, default=SO_LUONG_MAC_DINH)
    parser_du_doan.set_defaults(func=du_doan)

    args = bo_parser.parse_args()
    args.func(args)
