"""M3 - YOLOv8n (muc 6 Pipeline.md), bai 1: chi PIO.

Ho tro ca mo hinh chinh (E1/E4/E5), E2 cheo chuong (P -> C) va E6 (tat mau / CLAHE),
cung ham du doan 1 anh cho Demo Gradio.

Cac lenh (chay tu thu muc goc du an):
  train   --bien_the chinh|e2|no_color|clahe [--epochs 60] [--batch 6] [--imgsz 960]
  du_doan --bien_the chinh|e2|no_color|clahe --ds goi_y_val|pio_test|e2_test|m3_e2_val
  anh     --bien_the chinh --anh <duong_dan_anh> [--conf 0.25]
"""
import argparse
import collections
import csv
import os
import shutil
import subprocess

import numpy as np
from PIL import Image

try:
    import cau_hinh as C
except ImportError:
    from pipeline import cau_hinh as C

THU_MUC = os.path.join(C.TRONG_SO, 'm3')

BIEN_THE = {
    'chinh': {
        'mo_hinh': 'm3',
        'train_key': 'm3_train',
        'ds_train': 'goi_y_train_con',
        'ds_val': 'goi_y_val',
        'ds_test': 'pio_test',
        'color_aug': True,
        'clahe': False,
        'e2': False,
    },
    'e2': {
        'mo_hinh': 'm3_e2',
        'train_key': 'm3_e2_train',
        'ds_train': 'm3_e2_train',
        'ds_val': 'm3_e2_val',
        'ds_test': 'e2_test',
        'color_aug': True,
        'clahe': False,
        'e2': True,
    },
    'no_color': {
        'mo_hinh': 'm3_no_color',
        'train_key': 'm3_no_color_train',
        'ds_train': 'goi_y_train_con',
        'ds_val': 'goi_y_val',
        'ds_test': 'pio_test',
        'color_aug': False,
        'clahe': False,
        'e2': False,
    },
    'clahe': {
        'mo_hinh': 'm3_clahe',
        'train_key': 'm3_clahe_train',
        'ds_train': 'goi_y_train_con',
        'ds_val': 'goi_y_val',
        'ds_test': 'pio_test',
        'color_aug': True,
        'clahe': True,
        'e2': False,
    },
}


def _import_danh_gia():
    try:
        import danh_gia as G
        return G
    except ImportError:
        from pipeline import danh_gia as G
        return G


def _git_commit():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=C.GOC,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return 'unknown'


def _clahe_bgr(bgr, clip_limit=2.0, tile_grid=(8, 8)):
    import cv2

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def _duong_dan_clahe(anh):
    norm = anh.replace('\\', '/')
    marker = 'Datasets/PIO/'
    rel = norm.split(marker, 1)[1] if marker in norm else os.path.basename(norm)
    return os.path.join(C.DU_LIEU, 'clahe', *rel.split('/'))


def chuan_bi_clahe(ds, clip_limit=2.0, tile_grid=(8, 8)):
    """Tao cay anh CLAHE + nhan YOLO tuong ung (giu dung cau truc images/<split>/ -> labels/<split>/)."""
    import cv2

    out_paths = []
    tao_moi = 0
    for anh in ds:
        src_img = C.tuyet_doi(anh)
        dst_img = _duong_dan_clahe(anh)
        src_lbl = C.nhan_cua(anh)
        dst_lbl = _duong_dan_clahe(os.path.relpath(src_lbl, C.GOC)) if src_lbl else None

        if not os.path.isfile(dst_img):
            os.makedirs(os.path.dirname(dst_img), exist_ok=True)
            bgr = cv2.imread(src_img)
            if bgr is None:
                raise FileNotFoundError(f'Khong doc duoc anh: {src_img}')
            cv2.imwrite(dst_img, _clahe_bgr(bgr, clip_limit=clip_limit, tile_grid=tile_grid))
            tao_moi += 1

        if src_lbl and os.path.isfile(src_lbl) and dst_lbl and not os.path.isfile(dst_lbl):
            os.makedirs(os.path.dirname(dst_lbl), exist_ok=True)
            shutil.copy2(src_lbl, dst_lbl)

        out_paths.append(dst_img)

    if tao_moi:
        print(f'CLAHE: da tao {tao_moi} anh moi trong {os.path.join(C.DU_LIEU, "clahe")}')
    return out_paths


def _xoa_cache_yolo(ds_paths):
    """Xoa file .cache cua Ultralytics canh thu muc labels de tranh nham giua cac bien the."""
    seen = set()
    for p in ds_paths:
        norm = os.path.abspath(p).replace('\\', '/')
        if '/images/' not in norm:
            continue
        lbl_dir = norm.rsplit('/images/', 1)[0] + '/labels'
        if not os.path.isdir(lbl_dir):
            continue
        for name in os.listdir(lbl_dir):
            if name.endswith('.cache'):
                f = os.path.join(lbl_dir, name)
                if f not in seen:
                    seen.add(f)
                    os.remove(f)


def _md5_theo_anh():
    """Doc splits/pio_md5.txt -> {ten_file_anh: md5} va {md5: [ten_file_anh]}."""
    path = os.path.join(C.SPLIT, 'pio_md5.txt')
    by_name, by_md5 = {}, collections.defaultdict(list)
    with open(path, encoding='utf-8') as h:
        for line in h:
            parts = line.split()
            if len(parts) != 2:
                continue
            digest, rel = parts[0], parts[1].lstrip('*')
            base = os.path.basename(rel)
            by_name[base] = digest
            by_md5[digest].append(base)
    return by_name, by_md5


def _vector_xam_64x36(paths):
    vecs = []
    for p in paths:
        with Image.open(C.tuyet_doi(p)) as im:
            im.draft('L', (320, 180))
            arr = np.asarray(im.convert('L').resize((64, 36)), dtype=np.float32).ravel()
        arr -= arr.mean()
        arr /= float(np.linalg.norm(arr)) + 1e-9
        vecs.append(arr)
    return np.vstack(vecs) if vecs else np.zeros((0, 64 * 36), dtype=np.float32)


def tao_tap_e2(kiem_tra_tuong_quan=True):
    """Tao tap train/val cho E2 (chi chuong P) tu e2_train, loai anh trung MD5/tuong quan > 0.85 voi e2_test (chuong C)."""
    e2_tr = C.doc_ds('e2_train')
    e2_te = C.doc_ds('e2_test')
    tr_con = set(C.doc_ds('goi_y_train_con'))
    va_chung = set(C.doc_ds('goi_y_val'))
    pio_tr = set(C.doc_ds('pio_train'))

    by_name, _ = _md5_theo_anh()
    c_md5s = {by_name[os.path.basename(p)] for p in e2_te if os.path.basename(p) in by_name}
    loai_md5 = [p for p in e2_tr if by_name.get(os.path.basename(p)) in c_md5s]
    loai_set = set(loai_md5)

    loai_corr = []
    if kiem_tra_tuong_quan and e2_tr and e2_te:
        co_du_anh = all(os.path.isfile(C.tuyet_doi(p)) for p in e2_tr[:3] + e2_te[:3])
        if co_du_anh and all(os.path.isfile(C.tuyet_doi(p)) for p in e2_tr + e2_te):
            cand = [p for p in e2_tr if p not in loai_set]
            if cand:
                x_p = _vector_xam_64x36(cand)
                x_c = _vector_xam_64x36(e2_te)
                max_sim = (x_p @ x_c.T).max(axis=1)
                for p, sim in zip(cand, max_sim):
                    if float(sim) > 0.85:
                        loai_corr.append((p, round(float(sim), 4)))
                        loai_set.add(p)

    sach = [p for p in e2_tr if p not in loai_set]
    tr_e2 = [p for p in sach if p in tr_con]
    va_e2 = [p for p in sach if p in va_chung]

    # Kiem tra nghiem ngat tinh tach biet va chi chuong P
    assert set(tr_e2) & set(va_e2) == set(), 'E2 train va val bi chong cheo'
    assert (set(tr_e2) | set(va_e2)) & set(e2_te) == set(), 'E2 train/val bi trung duong dan voi e2_test'
    assert (set(tr_e2) | set(va_e2)) <= pio_tr, 'E2 train/val phai nam hoan toan trong pio_train'
    for p in tr_e2 + va_e2:
        if not os.path.basename(p).startswith('P-'):
            raise SystemExit(f'E2 chi duoc dung anh chuong P, phat hien: {p}')

    f_tr = C.ghi_ds(os.path.join(C.DU_LIEU, 'm3_e2_train.txt'), tr_e2)
    f_va = C.ghi_ds(os.path.join(C.DU_LIEU, 'm3_e2_val.txt'), va_e2)
    print(
        f'E2 split: train={len(tr_e2)}, val={len(va_e2)}, '
        f'loai_md5={len(loai_md5)} {[os.path.basename(x) for x in loai_md5]}, '
        f'loai_corr={len(loai_corr)}'
    )
    return f_tr, f_va, {
        'loai_md5': [os.path.basename(x) for x in loai_md5],
        'loai_corr': [(os.path.basename(p), s) for p, s in loai_corr],
    }


def _khong_lan_test(ds, ten, test_name='pio_test'):
    lan = set(ds) & set(C.doc_ds(test_name))
    if lan:
        raise SystemExit(f'{ten} co {len(lan)} anh thuoc {test_name}. Khong duoc dung anh test khi train/val.')


def kiem_tra_tap(cfg, ds_train_name, ds_val_name):
    tr = C.doc_ds(ds_train_name)
    va = C.doc_ds(ds_val_name)
    if set(tr) & set(va):
        raise SystemExit(f'{ds_train_name} va {ds_val_name} co anh trung nhau.')
    _khong_lan_test(tr, ds_train_name, 'pio_test')
    _khong_lan_test(va, ds_val_name, 'pio_test')
    if cfg['e2']:
        _khong_lan_test(tr, ds_train_name, 'e2_test')
        _khong_lan_test(va, ds_val_name, 'e2_test')
        for p in tr + va:
            if not os.path.basename(p).startswith('P-'):
                raise SystemExit(f'E2 khong duoc dung anh ngoai chuong P: {p}')
    C.kiem_tra_da_don(tr)
    C.kiem_tra_da_don(va)
    return tr, va


def tao_yaml_yolo(bien_the, tr_paths, va_paths):
    """Ghi danh sach duong dan tuyet doi + file data.yaml vao ket_qua/du_lieu/."""
    f_tr = os.path.join(C.DU_LIEU, f'm3_{bien_the}_yolo_train.txt')
    f_va = os.path.join(C.DU_LIEU, f'm3_{bien_the}_yolo_val.txt')
    f_yaml = os.path.join(C.DU_LIEU, f'm3_{bien_the}_data.yaml')
    C.ghi_ds(f_tr, [os.path.abspath(p).replace('\\', '/') for p in tr_paths])
    C.ghi_ds(f_va, [os.path.abspath(p).replace('\\', '/') for p in va_paths])
    with open(f_yaml, 'w', encoding='utf-8', newline='\n') as h:
        h.write(
            f"train: {os.path.abspath(f_tr).replace(os.sep, '/')}\n"
            f"val: {os.path.abspath(f_va).replace(os.sep, '/')}\n\n"
            "nc: 1\n"
            "names: ['ga']\n"
        )
    return f_yaml


def _chon_epoch_tot_nhat(run_dir):
    """Doc results.csv tim epoch (1-based) co metrics/mAP50-95(B) cao nhat."""
    f_csv = os.path.join(run_dir, 'results.csv')
    if not os.path.isfile(f_csv):
        return None
    with open(f_csv, newline='', encoding='utf-8') as h:
        rows = [{k.strip(): v.strip() for k, v in r.items() if k is not None} for r in csv.DictReader(h)]
    if not rows:
        return None
    ep_min = min(int(float(r['epoch'])) for r in rows)
    best_ep_1, best_mp, best_ap50 = None, -1.0, 0.0
    for row in rows:
        raw_ep = int(float(row['epoch']))
        ep_1 = raw_ep + 1 if ep_min == 0 else raw_ep
        mp = float(row.get('metrics/mAP50-95(B)', -1.0))
        ap50 = float(row.get('metrics/mAP50(B)', 0.0))
        if mp > best_mp:
            best_mp = mp
            best_ap50 = ap50
            best_ep_1 = ep_1
    if best_ep_1 is None:
        return None
    # Ultralytics v8.4.x luu epoch0.pt cho epoch 1 (zero-based) hoac epoch1.pt
    w_dir = os.path.join(run_dir, 'weights')
    cand_0 = os.path.join(w_dir, f'epoch{best_ep_1 - 1}.pt')
    cand_1 = os.path.join(w_dir, f'epoch{best_ep_1}.pt')
    pt = cand_0 if os.path.isfile(cand_0) else (cand_1 if os.path.isfile(cand_1) else os.path.join(w_dir, 'best.pt'))
    return best_ep_1, best_mp, best_ap50, pt


def _tat_albumentations_ngam_dinh(args):
    """Tat Albumentations ngam dinh (Blur, MedianBlur, ToGray, CLAHE) neu co san tren Colab."""
    try:
        import albumentations as A
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if 'augmentations' in DEFAULT_CFG_DICT:
            args['augmentations'] = [A.NoOp(p=1.0)]
            return
    except Exception:
        pass

    try:
        import ultralytics.data.augment as u_aug

        cls = getattr(u_aug, 'Albumentations', None)
        if cls is not None and not getattr(cls, '_m3_disabled', False):
            def _noop_init(self, p=1.0, transforms=None):
                self.p = p
                self.transform = None
                self.contains_spatial = False

            cls.__init__ = _noop_init
            cls._m3_disabled = True
            print('Da tat Albumentations ngam dinh cua Ultralytics (tranh CLAHE/ToGray ngau nhien).')
    except Exception:
        pass


def _tham_so_train(cfg, f_yaml, a, run_root, run_name):
    args = dict(
        data=f_yaml,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        iou=a.iou,
        max_det=C.MAX_DET,
        seed=a.seed,
        workers=a.workers,
        device=a.device if a.device else None,
        project=run_root,
        name=run_name,
        exist_ok=True,
        save=True,
        save_period=1,
        val=True,
        plots=True,
        # Ghim ro augmentation de cac phien ban Ultralytics khac nhau van nhat quan
        hsv_h=0.05 if cfg['color_aug'] else 0.0,
        hsv_s=0.9 if cfg['color_aug'] else 0.0,
        hsv_v=0.4 if cfg['color_aug'] else 0.0,
        flipud=0.5,
        fliplr=0.5,
        scale=0.7,
        translate=0.1,
        mosaic=1.0,
        close_mosaic=10,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
    )
    if args['device'] is None:
        del args['device']

    _tat_albumentations_ngam_dinh(args)
    return args


def _khoi_phuc_backup_resume(f_last_run, run_dir, backup_dir):
    """Khoi phuc results.csv va best.pt tu backup_dir/thu muc chua last.pt truoc khi resume."""
    w_dir = os.path.join(run_dir, 'weights')
    os.makedirs(w_dir, exist_ok=True)
    nguon_dirs = [d for d in (backup_dir, os.path.dirname(f_last_run)) if d and os.path.isdir(d)]
    for d in nguon_dirs:
        f_csv_src = os.path.join(d, 'results.csv')
        f_csv_dst = os.path.join(run_dir, 'results.csv')
        if os.path.isfile(f_csv_src) and not os.path.isfile(f_csv_dst):
            shutil.copy2(f_csv_src, f_csv_dst)
        f_best_src = os.path.join(d, 'best.pt')
        f_best_dst = os.path.join(w_dir, 'best.pt')
        if os.path.isfile(f_best_src) and not os.path.isfile(f_best_dst):
            shutil.copy2(f_best_src, f_best_dst)


def _gan_backup_callback(model, run_dir, backup_dir):
    if not backup_dir:
        return
    os.makedirs(backup_dir, exist_ok=True)

    def _sao_luu_moi_epoch(_trainer):
        w_dir = os.path.join(run_dir, 'weights')
        for fname in ('last.pt', 'best.pt'):
            src = os.path.join(w_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(backup_dir, fname))
        f_csv = os.path.join(run_dir, 'results.csv')
        if os.path.isfile(f_csv):
            shutil.copy2(f_csv, os.path.join(backup_dir, 'results.csv'))

    model.add_callback('on_fit_epoch_end', _sao_luu_moi_epoch)


def tai_mo_hinh(bien_the='chinh', trong_so=None, device=None):
    """Tai model YOLOv8n mot lan va lay kem tham so suy luan da luu trong tham_so.json."""
    from ultralytics import YOLO

    if bien_the not in BIEN_THE:
        raise ValueError(f'Bien the khong hop le: {bien_the}')
    cfg = BIEN_THE[bien_the]
    ts = C.doc_tham_so().get(cfg['train_key'], {})
    f = trong_so or ts.get('trong_so')
    if not f:
        raise SystemExit(f'Chua co trong so cho {bien_the}. Chay train truoc hoac truyen --trong_so.')
    f_abs = C.tuyet_doi(f)
    if not os.path.isfile(f_abs):
        raise FileNotFoundError(f'Khong tim thay file trong so: {f_abs}')
    meta = {
        'trong_so': f,
        'imgsz': int(ts.get('imgsz', 960)),
        'iou': float(ts.get('iou', 0.6)),
        'max_det': int(ts.get('max_det', C.MAX_DET)),
        'clahe': bool(ts.get('clahe', cfg['clahe'])),
        'device': device,
    }
    return YOLO(f_abs), meta


def du_doan_mot_anh(model, anh_hoac_mang, imgsz=960, iou=0.6, conf=0.01, max_det=C.MAX_DET,
                    clahe=False, la_bgr=False, device=None):
    """Du doan 1 anh -> (boxes Nx4 float32 pixel anh goc, scores N float32)."""
    if isinstance(anh_hoac_mang, (str, os.PathLike)):
        if clahe:
            import cv2

            bgr = cv2.imread(str(anh_hoac_mang))
            if bgr is None:
                raise FileNotFoundError(f'Khong doc duoc anh: {anh_hoac_mang}')
            source = _clahe_bgr(bgr)
        else:
            source = str(anh_hoac_mang)
    elif isinstance(anh_hoac_mang, Image.Image):
        if clahe:
            import cv2

            rgb = np.asarray(anh_hoac_mang.convert('RGB'))
            source = _clahe_bgr(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        else:
            source = anh_hoac_mang.convert('RGB')
    else:
        arr = np.asarray(anh_hoac_mang)
        if clahe or la_bgr:
            import cv2

            bgr = arr if la_bgr else cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            source = _clahe_bgr(bgr) if clahe else bgr
        else:
            source = Image.fromarray(arr)

    kw = dict(source=source, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, verbose=False)
    if device:
        kw['device'] = device
    res = model.predict(**kw)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    boxes = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32).reshape(-1, 4)
    scores = res.boxes.conf.detach().cpu().numpy().astype(np.float32).reshape(-1)
    return boxes, scores


def chay_ds(model, ds, imgsz=960, iou=0.6, conf=0.01, max_det=C.MAX_DET, clahe=False, device=None):
    out = {}
    dh = C.DongHo()
    for i, anh in enumerate(ds):
        out[anh] = du_doan_mot_anh(
            model,
            C.tuyet_doi(anh),
            imgsz=imgsz,
            iou=iou,
            conf=conf,
            max_det=max_det,
            clahe=clahe,
            device=device,
        )
        if i % 50 == 0:
            print(f'  du doan {i}/{len(ds)}', flush=True)
    return out, dh() / max(len(ds), 1)


def train(a):
    import ultralytics
    from ultralytics import YOLO

    cfg = BIEN_THE[a.bien_the]
    e2_info = {}
    if cfg['e2']:
        _, _, e2_info = tao_tap_e2(kiem_tra_tuong_quan=not a.bo_loc_tuong_quan)

    ds_train_name = a.ds_train or cfg['ds_train']
    ds_val_name = a.ds_val or cfg['ds_val']
    tr, va = kiem_tra_tap(cfg, ds_train_name, ds_val_name)

    if cfg['clahe']:
        tr_paths = chuan_bi_clahe(tr)
        va_paths = chuan_bi_clahe(va)
    else:
        tr_paths = [C.tuyet_doi(p) for p in tr]
        va_paths = [C.tuyet_doi(p) for p in va]

    _xoa_cache_yolo(tr_paths + va_paths)
    f_yaml = tao_yaml_yolo(a.bien_the, tr_paths, va_paths)

    os.makedirs(THU_MUC, exist_ok=True)
    run_root = os.path.join(C.KQ, 'runs_m3')
    run_name = f'm3_{a.bien_the}'
    run_dir = os.path.join(run_root, run_name)

    if a.resume:
        f_last_run = a.resume if os.path.isfile(a.resume) else os.path.join(run_dir, 'weights', 'last.pt')
        if not os.path.isfile(f_last_run):
            raise SystemExit(f'Khong tim thay checkpoint de resume: {f_last_run}')
        print(f'Resume tu {f_last_run}')
        _khoi_phuc_backup_resume(f_last_run, run_dir, a.backup_dir)
        _tat_albumentations_ngam_dinh({})
        model = YOLO(f_last_run)
        _gan_backup_callback(model, run_dir, a.backup_dir)
        model.train(resume=True)
    else:
        print(
            f"{cfg['train_key']}: train {ds_train_name} ({len(tr)} anh), "
            f"val {ds_val_name} ({len(va)} anh), epochs={a.epochs}, imgsz={a.imgsz}, "
            f"batch={a.batch}, color_aug={cfg['color_aug']}, clahe={cfg['clahe']}"
        )
        model = YOLO(a.base_weights)
        _gan_backup_callback(model, run_dir, a.backup_dir)
        train_args = _tham_so_train(cfg, f_yaml, a, run_root, run_name)
        model.train(**train_args)

    actual_run_dir = str(getattr(getattr(model, 'trainer', None), 'save_dir', run_dir))
    chon = _chon_epoch_tot_nhat(actual_run_dir)
    w_dir = os.path.join(actual_run_dir, 'weights')
    if chon is not None:
        ep_tot, mp_yolo, ap50_yolo, src_best = chon
    else:
        ep_tot, mp_yolo, ap50_yolo, src_best = a.epochs, float('nan'), float('nan'), os.path.join(w_dir, 'best.pt')

    f_best = os.path.join(THU_MUC, f"m3_{a.bien_the}_best.pt")
    f_last = os.path.join(THU_MUC, f"m3_{a.bien_the}_last.pt")
    shutil.copy2(src_best, f_best)
    if os.path.isfile(os.path.join(w_dir, 'last.pt')):
        shutil.copy2(os.path.join(w_dir, 'last.pt'), f_last)

    # Do lai mAP50 / mAP50-95 tren val bang dung evaluator dung chung cua nhom (danh_gia.G.ap)
    G = _import_danh_gia()
    best_model = YOLO(f_best)
    pv, _ = chay_ds(
        best_model,
        va,
        imgsz=a.imgsz,
        iou=a.iou,
        conf=a.conf_du_doan,
        max_det=C.MAX_DET,
        clahe=cfg['clahe'],
        device=a.device,
    )
    gts = G.lay_gt(va)
    ap50_chung = float(G.ap(pv, gts, 0.5))
    mp_chung = float(np.nanmean([G.ap(pv, gts, t) for t in np.arange(0.5, 0.96, 0.05)]))
    print(
        f'Da chon epoch {ep_tot} ({os.path.basename(src_best)}) -> {f_best} | '
        f'val YOLO mAP50-95={mp_yolo:.4f} | val chung mAP50={ap50_chung:.4f}, mAP50-95={mp_chung:.4f}'
    )

    extra = {}
    if e2_info:
        extra['e2_loai_trung_C'] = e2_info

    C.ghi_tham_so(
        cfg['train_key'],
        epoch=int(ep_tot),
        trong_so=os.path.relpath(f_best, C.GOC).replace('\\', '/'),
        ds_train=ds_train_name,
        val=ds_val_name,
        so_anh_train=len(tr),
        so_anh_val=len(va),
        imgsz=int(a.imgsz),
        batch=int(a.batch),
        iou=float(a.iou),
        max_det=int(C.MAX_DET),
        conf_du_doan=float(a.conf_du_doan),
        color_aug=bool(cfg['color_aug']),
        clahe=bool(cfg['clahe']),
        epochs_da_chay=int(a.epochs),
        val_mAP50=round(ap50_chung, 4),
        val_mAP50_95=round(mp_chung, 4),
        val_yolo_mAP50=round(ap50_yolo, 4) if np.isfinite(ap50_yolo) else None,
        val_yolo_mAP50_95=round(mp_yolo, 4) if np.isfinite(mp_yolo) else None,
        ultralytics=getattr(ultralytics, '__version__', 'unknown'),
        git_commit=_git_commit(),
        seed=int(a.seed),
        **extra,
    )


def du_doan(a):
    cfg = BIEN_THE[a.bien_the]
    ds_name = a.ds or cfg['ds_val']
    if cfg['e2'] and ds_name in ('m3_e2_train', 'm3_e2_val') and not os.path.isfile(os.path.join(C.DU_LIEU, ds_name + '.txt')):
        tao_tap_e2()
    ds = C.doc_ds(ds_name)
    model, meta = tai_mo_hinh(a.bien_the, trong_so=a.trong_so, device=a.device)

    imgsz = a.imgsz if a.imgsz is not None else meta['imgsz']
    iou = a.iou if a.iou is not None else meta['iou']
    conf = a.conf if a.conf is not None else float(
        C.doc_tham_so().get(cfg['train_key'], {}).get('conf_du_doan', 0.01)
    )
    clahe = meta['clahe']

    print(
        f"Du doan {cfg['mo_hinh']} ({a.bien_the}) tren {ds_name}: {len(ds)} anh, "
        f"trong_so={meta['trong_so']}, imgsz={imgsz}, iou={iou}, conf={conf}, clahe={clahe}"
    )
    out, t = chay_ds(
        model,
        ds,
        imgsz=imgsz,
        iou=iou,
        conf=conf,
        max_det=meta['max_det'],
        clahe=clahe,
        device=a.device,
    )
    f_out = C.ten_du_doan(cfg['mo_hinh'], a.nhan, ds_name)
    C.luu_du_doan(
        f_out,
        out,
        mo_hinh=cfg['mo_hinh'],
        bien_the=a.bien_the,
        ds=ds_name,
        trong_so=meta['trong_so'],
        imgsz=imgsz,
        iou=iou,
        conf=conf,
        max_det=meta['max_det'],
        clahe=clahe,
        giay_moi_anh=t,
    )
    print(f'{len(ds)} anh, {t:.4f} giay/anh')


def cmd_anh(a):
    cfg = BIEN_THE[a.bien_the]
    model, meta = tai_mo_hinh(a.bien_the, trong_so=a.trong_so, device=a.device)
    conf = a.conf if a.conf is not None else float(C.doc_tham_so().get(cfg['mo_hinh'], {}).get('nguong', 0.25))
    boxes, scores = du_doan_mot_anh(
        model,
        a.anh,
        imgsz=a.imgsz or meta['imgsz'],
        iou=a.iou or meta['iou'],
        conf=conf,
        max_det=meta['max_det'],
        clahe=meta['clahe'],
        device=a.device,
    )
    print(f'{a.anh} | bien_the={a.bien_the} | conf>={conf:.4f} -> {len(boxes)} con ga')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='lenh', required=True)

    p_tr = sub.add_parser('train')
    p_tr.add_argument('--bien_the', choices=list(BIEN_THE), default='chinh')
    p_tr.add_argument('--ds_train')
    p_tr.add_argument('--ds_val')
    p_tr.add_argument('--base_weights', default='yolov8n.pt')
    p_tr.add_argument('--epochs', type=int, default=60)
    p_tr.add_argument('--imgsz', type=int, default=960)
    p_tr.add_argument('--batch', type=int, default=6)
    p_tr.add_argument('--iou', type=float, default=0.6)
    p_tr.add_argument('--conf_du_doan', type=float, default=0.01)
    p_tr.add_argument('--workers', type=int, default=4)
    p_tr.add_argument('--seed', type=int, default=0)
    p_tr.add_argument('--device', default='')
    p_tr.add_argument('--backup_dir', default='', help='Thu muc Drive de sao luu last.pt/best.pt sau moi epoch')
    p_tr.add_argument('--resume', default='', help='Duong dan last.pt de chay tiep neu Colab ngat ket noi')
    p_tr.add_argument('--bo_loc_tuong_quan', action='store_true', help='E2: chi loc MD5, bo qua loc tuong quan anh')
    p_tr.set_defaults(func=train)

    p_pr = sub.add_parser('du_doan')
    p_pr.add_argument('--bien_the', choices=list(BIEN_THE), default='chinh')
    p_pr.add_argument('--ds', help='Mac dinh lay tap val cua bien the (goi_y_val / m3_e2_val) hoac pio_test / e2_test')
    p_pr.add_argument('--trong_so')
    p_pr.add_argument('--imgsz', type=int)
    p_pr.add_argument('--iou', type=float)
    p_pr.add_argument('--conf', type=float)
    p_pr.add_argument('--device', default='')
    p_pr.add_argument('--nhan', default='chinh')
    p_pr.set_defaults(func=du_doan)

    p_im = sub.add_parser('anh')
    p_im.add_argument('--bien_the', choices=list(BIEN_THE), default='chinh')
    p_im.add_argument('--anh', required=True)
    p_im.add_argument('--trong_so')
    p_im.add_argument('--imgsz', type=int)
    p_im.add_argument('--iou', type=float)
    p_im.add_argument('--conf', type=float)
    p_im.add_argument('--device', default='')
    p_im.set_defaults(func=cmd_anh)

    a = p.parse_args()
    a.func(a)


if __name__ == '__main__':
    main()
