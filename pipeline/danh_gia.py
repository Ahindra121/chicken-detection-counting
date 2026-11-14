"""Danh gia dung chung cho M1, M2, M3 (muc 8.1 Pipeline.md), bai 1: chi PIO.

Dau vao la file du doan JSON do code cua tung nguoi tao ra (dinh dang: xem pipeline/README.md).
Moi mo hinh luu MOI khung co diem tu muc rat thap tro len, de chon nguong sau tren val.
Cac lenh chon_nguong, do, vung_trong deu tu chay kiem_tra truoc; file sai dinh dang hoac thieu anh se bi tu choi.

Cac lenh:
  kiem_tra     --du_doan <file.json>                      kiem tra file du doan dung dinh dang chua
  chon_nguong  --du_doan <val.json> --mo_hinh m3         chon nguong theo MAE tren val (tu tach tu pio_train), ghi vao tham_so.json
  do           --du_doan <pio_test.json> --mo_hinh m3 [--nhom]   precision, recall, mAP, MAE, MAPE, do lech (+ theo nhom E4)
  vung_trong   --du_doan <pio_test.json> --mo_hinh m3     ti le vung chuong trong bi bao nham (E5)
  tong_hop     [--nhan chinh]                             in bang ket qua tu cac file trong ket_qua/bao_cao
"""
import argparse
import collections
import json
import os
import re

import numpy as np

import cau_hinh as C


# ---------------- ghep khung ----------------
def ghep(b, s, g, th_iou=.5):
    """Ghep tham lam theo diem giam dan. Tra ve (tp theo thu tu diem giam dan, diem da sap, chi so gt duoc ghep)."""
    o = s.argsort()[::-1]
    b, s = b[o], s[o]
    tp = np.zeros(len(b), bool)
    gt_ok = np.full(len(g), -1)
    if len(b) and len(g):
        M = C.iou(b, g)
        for i in range(len(b)):
            m = M[i].copy()
            m[gt_ok >= 0] = 0
            j = m.argmax()
            if m[j] >= th_iou:
                tp[i] = True
                gt_ok[j] = i
    return tp, s, gt_ok


def ap(du_doan, gts, th_iou=.5):
    S, T, N = [], [], 0
    for k, g in gts.items():
        N += len(g)
        b, s = du_doan.get(k, (np.zeros((0, 4)), np.zeros(0)))
        tp, ss, _ = ghep(b, s, g, th_iou)
        S.append(ss)
        T.append(tp)
    if N == 0:
        return float('nan')
    S, T = np.concatenate(S), np.concatenate(T)
    T = T[S.argsort()[::-1]]
    tp, fp = T.cumsum(), (~T).cumsum()
    rec, pre = tp / N, tp / np.maximum(tp + fp, 1)
    pre = np.maximum.accumulate(pre[::-1])[::-1] if len(pre) else pre
    return float(np.mean([pre[rec >= r].max() if (rec >= r).any() else 0 for r in np.linspace(0, 1, 101)]))


def dem(du_doan, gts, th):
    """MAE, MAPE, do lech, precision, recall (IoU 0,5) o nguong th."""
    e, rel, sgn, TP, NP, NG = [], [], [], 0, 0, 0
    for k, g in gts.items():
        b, s = du_doan.get(k, (np.zeros((0, 4)), np.zeros(0)))
        keep = s >= th
        n = int(keep.sum())
        e.append(abs(n - len(g)))
        sgn.append(n - len(g))
        if len(g):
            rel.append(abs(n - len(g)) / len(g))
        tp, _, _ = ghep(b[keep], s[keep], g)
        TP += int(tp.sum())
        NP += n
        NG += len(g)
    return dict(MAE=float(np.mean(e)), MAPE=float(np.mean(rel)) if rel else float('nan'), do_lech=float(np.mean(sgn)),
                precision=TP / max(NP, 1), recall=TP / max(NG, 1), so_anh=len(gts))


def chon_nguong(du_doan, gts):
    s = np.concatenate([v[1] for v in du_doan.values() if len(v[1])])
    cand = np.unique(np.quantile(s, np.linspace(0, .999, 300)))
    mae = [dem(du_doan, gts, t)['MAE'] for t in cand]
    i = int(np.argmin(mae))
    return float(cand[i]), float(mae[i])


def lay_gt(anh_list):
    return {a: C.doc_gt(a) for a in anh_list}


# ---------------- nhom cho E4 ----------------
def nhom_cua(anh, n):
    out = {'mat_do': '<=100' if n <= 100 else ('101-300' if n <= 300 else '>300')}
    m = re.match(r'([A-Z])-W(\d)', os.path.basename(anh))
    if m:
        out['chuong'] = m.group(1)
        out['tuan'] = f'tuan{m.group(2)}'
        out['chuong_tuan'] = f'{m.group(1)}-tuan{m.group(2)}'
    return out


# ---------------- in, luu ----------------
def in_dong(ten, d):
    print(f"  {ten:22s} anh={d['so_anh']:4d}  MAE={d['MAE']:7.2f}  MAPE={d['MAPE'] * 100:6.1f}%  lech={d['do_lech']:+7.2f}"
          f"  P={d['precision']:.3f}  R={d['recall']:.3f}")


def nguong_cua(mo_hinh, nguong):
    if nguong is not None:
        return nguong
    t = C.doc_tham_so().get(mo_hinh, {})
    if 'nguong' not in t:
        raise SystemExit(f'Chua co nguong cho {mo_hinh}. Chay `chon_nguong` tren val truoc, hoac truyen --nguong.')
    return t['nguong']


def luu_bao_cao(f_du_doan, ten_lenh, kq):
    f = os.path.join(C.BAO_CAO, os.path.basename(f_du_doan).replace('.json', f'_{ten_lenh}.json'))
    json.dump(kq, open(f, 'w'), indent=1, ensure_ascii=False)
    print('Da luu', f)


def kiem_tra(du_doan, meta):
    """Tra ve (loi, canh_bao). Co loi thi khong cham."""
    from PIL import Image
    loi, cb = [], []
    for k in ['mo_hinh', 'ds', 'giay_moi_anh']:
        if k not in meta:
            loi.append(f'meta thieu "{k}" (truyen vao luu_du_doan, vd mo_hinh="m2", ds="pio_test", giay_moi_anh=t)')
    if 'ds' in meta:
        ds = C.doc_ds(meta['ds'])
        thieu, thua = set(ds) - set(du_doan), set(du_doan) - set(ds)
        if thieu:
            loi.append(f'thieu {len(thieu)}/{len(ds)} anh cua {meta["ds"]} (anh khong co khung nao van phai co, voi danh sach rong), vd {sorted(thieu)[:2]}')
        if thua:
            loi.append(f'co {len(thua)} anh khong thuoc {meta["ds"]} (ten anh phai giong het dong trong file danh sach), vd {sorted(thua)[:2]}')
    so_khung, diem, ngoai_anh = [], [], 0
    for k, (b, s) in du_doan.items():
        so_khung.append(len(b))
        diem.append(s)
        if len(b) == 0:
            continue
        if not (np.isfinite(b).all() and np.isfinite(s).all()):
            loi.append(f'{k}: co gia tri NaN/inf')
        if ((b[:, 2] <= b[:, 0]) | (b[:, 3] <= b[:, 1])).any():
            loi.append(f'{k}: khung phai la [x1, y1, x2, y2] voi x2 > x1, y2 > y1')
        if os.path.isfile(C.tuyet_doi(k)) and ngoai_anh < 3:
            W, H = Image.open(C.tuyet_doi(k)).size
            if (b[:, [0, 1]] < -2).any() or (b[:, 2] > W + 2).any() or (b[:, 3] > H + 2).any():
                ngoai_anh += 1
                cb.append(f'{k}: co khung nam ngoai anh {W}x{H}')
    tat_ca = np.concatenate(diem) if diem and sum(map(len, diem)) else np.zeros(0)
    if len(tat_ca) and np.concatenate([b for b, _ in du_doan.values() if len(b)]).max() <= 2.0:
        loi.append('toa do lon nhat <= 2: phai la pixel tren anh goc 1920x1080, khong phai toa do chuan hoa 0-1')
    if so_khung and max(so_khung) in (100, 300, 1000):
        cb.append(f'nhieu nhat {max(so_khung)} khung/anh: co the dang bi gioi han mac dinh, phai cho toi thieu 1500')
    if len(tat_ca) and len(set(np.round(tat_ca, 3))) < 20:
        cb.append('diem gan nhu khong doi: chon_nguong can diem lien tuc (vd do tin cay, diem SVM)')
    loi = loi[:10]
    print(f"So anh: {len(du_doan)}, so khung/anh: it nhat {min(so_khung, default=0)}, nhieu nhat {max(so_khung, default=0)}, "
          f"diem tu {tat_ca.min() if len(tat_ca) else 0:.3f} den {tat_ca.max() if len(tat_ca) else 0:.3f}")
    for x in cb:
        print('  CANH BAO:', x)
    for x in loi:
        print('  LOI:', x)
    print('KIEM TRA:', 'DAT' if not loi else 'KHONG DAT')
    return loi, cb


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument('lenh', choices=['kiem_tra', 'chon_nguong', 'do', 'vung_trong', 'tong_hop'])
    ap_.add_argument('--du_doan')
    ap_.add_argument('--mo_hinh', help='m1 / m2 / m3 (hoac ten bien the, vd m3_e2)')
    ap_.add_argument('--nguong', type=float)
    ap_.add_argument('--nhom', action='store_true', help='tach ket qua theo nhom (E4)')
    ap_.add_argument('--nhan', default='chinh', help='tong_hop: nhan trong ten file du doan test, mac dinh "chinh"')
    a = ap_.parse_args()

    if a.lenh == 'tong_hop':
        return tong_hop(a.nhan)

    du_doan, meta = C.doc_du_doan(a.du_doan)
    print('Du doan:', a.du_doan, '|', meta)
    loi, _ = kiem_tra(du_doan, meta)
    if a.lenh == 'kiem_tra':
        return
    if loi:
        raise SystemExit('File du doan chua dung dinh dang, sua roi chay lai.')

    if a.lenh == 'chon_nguong':
        # Val do moi nguoi tu tach, nhung phai nam trong pio_train va khong co anh test
        lan_test = set(du_doan) & set(C.doc_ds('pio_test'))
        ngoai_train = set(du_doan) - set(C.doc_ds('pio_train'))
        if lan_test or ngoai_train:
            raise SystemExit(f'Khong chon nguong: tap val co {len(lan_test)} anh test va {len(ngoai_train)} anh ngoai pio_train. '
                             'Val phai tach tu pio_train.')
        gts = lay_gt(du_doan)
        th, mae = chon_nguong(du_doan, gts)
        print(f'Nguong chon tren val theo MAE: {th:.4f} (MAE val = {mae:.2f})')
        in_dong('val', dem(du_doan, gts, th))
        C.ghi_tham_so(a.mo_hinh, nguong=th, mae_val=mae, du_doan_val=os.path.basename(a.du_doan))
        return

    th = nguong_cua(a.mo_hinh, a.nguong)
    print(f'Nguong dung: {th:.4f}')

    if a.lenh == 'do':
        gts = lay_gt(du_doan)
        d = dem(du_doan, gts, th)
        d['mAP50'] = ap(du_doan, gts, .5)
        d['mAP50_95'] = float(np.nanmean([ap(du_doan, gts, t) for t in np.arange(.5, .96, .05)]))
        kq = {'nguong': th, 'giay_moi_anh': meta.get('giay_moi_anh'), 'tong': d}
        in_dong('tong', d)
        print(f"  {'':22s} mAP50={d['mAP50']:.3f}  mAP50-95={d['mAP50_95']:.3f}")
        if a.nhom:
            kq['nhom'] = {}
            G = collections.defaultdict(dict)
            for k, g in gts.items():
                for loai, gt_nhom in nhom_cua(k, len(g)).items():
                    G[(loai, gt_nhom)][k] = g
            print('Theo nhom (E4):')
            for (loai, gt_nhom) in sorted(G):
                d = dem(du_doan, G[(loai, gt_nhom)], th)
                kq['nhom'][f'{loai}={gt_nhom}'] = d
                in_dong(f'{loai}={gt_nhom}', d)
        luu_bao_cao(a.du_doan, 'do', kq)

    elif a.lenh == 'vung_trong':
        V = json.load(open(os.path.join(C.SPLIT, 'e5_vung_trong.json')))
        nham = tong = 0
        for k, (x, y, w) in V.items():
            if k not in du_doan:
                continue
            b, s = du_doan[k]
            b = b[s >= th]
            cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
            tong += 1
            nham += bool(((cx >= x) & (cx < x + w) & (cy >= y) & (cy < y + w)).any())
        kq = dict(nguong=th, so_vung=tong, vung_bi_bao_nham=nham, ti_le=nham / max(tong, 1))
        print(f'Vung chuong trong bi bao nham: {nham}/{tong} = {kq["ti_le"] * 100:.1f}%')
        luu_bao_cao(a.du_doan, 'vung_trong', kq)


def tong_hop(nhan='chinh'):
    """In bang ket qua chinh (E1 + E5 vung trong) tu cac file bao cao co san."""
    def lay(ten, *keys):
        f = os.path.join(C.BAO_CAO, ten)
        if not os.path.isfile(f):
            return '-'
        d = json.load(open(f))
        for k in keys:
            d = d.get(k, {}) if isinstance(d, dict) else {}
        return d if d != {} else '-'

    def f(v, kieu='{:.3f}'):
        return kieu.format(v) if isinstance(v, (int, float)) else v

    print(f'Ket qua tren pio_test, file du doan nhan {nhan}')
    print('| Mo hinh | mAP50 | mAP50-95 | Precision | Recall | MAE | MAPE | Do lech | Vung trong bao nham | Giay/anh |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for m in ['m1', 'm2', 'm3']:
        p = f'{m}_{nhan}_pio_test_do.json'
        q = f'{m}_{nhan}_pio_test_vung_trong.json'
        print(f"| {m} | {f(lay(p, 'tong', 'mAP50'))} | {f(lay(p, 'tong', 'mAP50_95'))}"
              f" | {f(lay(p, 'tong', 'precision'))} | {f(lay(p, 'tong', 'recall'))}"
              f" | {f(lay(p, 'tong', 'MAE'), '{:.2f}')} | {f(lay(p, 'tong', 'MAPE'), '{:.1%}')}"
              f" | {f(lay(p, 'tong', 'do_lech'), '{:+.2f}')} | {f(lay(q, 'ti_le'), '{:.1%}')}"
              f" | {f(lay(p, 'giay_moi_anh'), '{:.2f}')} |")
    print('Chua co so lieu thi hien "-".')


if __name__ == '__main__':
    main()
