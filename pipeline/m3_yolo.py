"""M3 - YOLOv8n (muc 6 Pipeline.md), bai 1: chi PIO, dem ga (E1, E2).

Cac lenh (chay tu thu muc goc du an):
  train   [--epochs 60] [--batch 6] [--imgsz 960]   train tren tap train, chon epoch theo mAP50-95 tren tap val
  du_doan --ds val|test                             du doan, luu ket_qua/du_doan/m3_chinh_{ds}.json
  anh     --anh <duong_dan_anh> [--conf 0.25]       dem ga tren 1 anh

Ultralytics tu doc thu muc labels canh anh va ghi file .cache vao do. De khong sua Datasets/PIO (ban goc),
M3 chep anh sang ket_qua/du_lieu/m3_yolo/ va ghi nhan da bo 5 khung kich thuoc 0, roi train tren ban chep nay.
"""
import argparse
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
DU_LIEU_YOLO = os.path.join(C.DU_LIEU, 'm3_yolo')
MO_HINH = 'm3'
TRAIN_KEY = 'm3_train'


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


def kiem_tra_tap(ds_train_name, ds_val_name):
    tr = C.doc_ds(ds_train_name)
    va = C.doc_ds(ds_val_name)
    if set(tr) & set(va):
        raise SystemExit(f'{ds_train_name} va {ds_val_name} co anh trung nhau.')
    lan = (set(tr) | set(va)) & set(C.doc_ds('test'))
    if lan:
        raise SystemExit(f'Train/val co {len(lan)} anh thuoc tap test. Khong duoc dung anh test khi train/val.')
    return tr, va


def chuan_bi_du_lieu_yolo(ds, ten_tap):
    """Chep anh sang ket_qua/du_lieu/m3_yolo/images/<ten_tap>/ va ghi nhan (bo khung kich thuoc 0)
    vao labels/<ten_tap>/. Khong ghi gi vao Datasets/PIO. Tra ve duong dan anh ban chep."""
    d_anh = os.path.join(DU_LIEU_YOLO, 'images', ten_tap)
    d_nhan = os.path.join(DU_LIEU_YOLO, 'labels', ten_tap)
    os.makedirs(d_anh, exist_ok=True)
    os.makedirs(d_nhan, exist_ok=True)
    out, chep_moi = [], 0
    for anh in ds:
        ten = os.path.basename(anh)
        dst = os.path.join(d_anh, ten)
        if not os.path.isfile(dst):
            # chep that, khong dung hardlink: ultralytics co the ghi lai anh JPEG loi
            shutil.copy2(C.tuyet_doi(anh), dst)
            chep_moi += 1
        src = C.nhan_cua(anh)
        dong = [l for l in open(src) if l.strip()] if src and os.path.isfile(src) else []
        giu = [l for l in dong if float(l.split()[3]) > 0 and float(l.split()[4]) > 0]
        with open(os.path.join(d_nhan, os.path.splitext(ten)[0] + '.txt'), 'w', newline='\n') as h:
            h.write('\n'.join(l.strip() for l in giu) + ('\n' if giu else ''))
        out.append(dst)
    # xoa cache cu cua ban chep (chi trong ket_qua/du_lieu/m3_yolo, khong dung den Datasets/PIO)
    f_cache = os.path.join(DU_LIEU_YOLO, 'labels', ten_tap + '.cache')
    if os.path.isfile(f_cache):
        os.remove(f_cache)
    print(f'{ten_tap}: {len(out)} anh trong {d_anh} (chep moi {chep_moi})')
    return out


def tao_yaml_yolo(tr_paths, va_paths):
    """Ghi danh sach duong dan tuyet doi + file data.yaml vao ket_qua/du_lieu/."""
    f_tr = os.path.join(C.DU_LIEU, 'm3_yolo_train.txt')
    f_va = os.path.join(C.DU_LIEU, 'm3_yolo_val.txt')
    f_yaml = os.path.join(C.DU_LIEU, 'm3_data.yaml')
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
            def _noop_init(self, p=1.0, transforms=None, flip_idx=None, *args, **kwargs):
                self.p = p
                self.flip_idx = flip_idx
                self.transform = None
                self.contains_spatial = False
                self.topology_transforms = []

            cls.__init__ = _noop_init
            cls._m3_disabled = True
            print('Da tat Albumentations ngam dinh cua Ultralytics (tranh CLAHE/ToGray ngau nhien).')
    except Exception:
        pass


def _tham_so_train(f_yaml, a, run_root, run_name):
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
        hsv_h=0.05,
        hsv_s=0.9,
        hsv_v=0.4,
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
        cur_dir = str(getattr(_trainer, 'save_dir', run_dir))
        w_dir = os.path.join(cur_dir, 'weights')
        for fname in ('last.pt', 'best.pt'):
            src = os.path.join(w_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(backup_dir, fname))
        f_csv = os.path.join(cur_dir, 'results.csv')
        if os.path.isfile(f_csv):
            shutil.copy2(f_csv, os.path.join(backup_dir, 'results.csv'))

    model.add_callback('on_fit_epoch_end', _sao_luu_moi_epoch)


def tai_mo_hinh(trong_so=None, device=None):
    """Tai model YOLOv8n mot lan va lay kem tham so suy luan da luu trong tham_so.json."""
    from ultralytics import YOLO

    ts = C.doc_tham_so().get(TRAIN_KEY, {})
    f = trong_so or ts.get('trong_so')
    if not f:
        raise SystemExit('Chua co trong so M3. Chay train truoc hoac truyen --trong_so.')
    f_abs = C.tuyet_doi(f)
    if not os.path.isfile(f_abs):
        raise FileNotFoundError(f'Khong tim thay file trong so: {f_abs}')
    meta = {
        'trong_so': f,
        'imgsz': int(ts.get('imgsz', 960)),
        'iou': float(ts.get('iou', 0.6)),
        'max_det': int(ts.get('max_det', C.MAX_DET)),
        'device': device,
    }
    return YOLO(f_abs), meta


def du_doan_mot_anh(model, anh_hoac_mang, imgsz=960, iou=0.6, conf=0.01, max_det=C.MAX_DET,
                    la_bgr=False, device=None):
    """Du doan 1 anh -> (boxes Nx4 float32 pixel anh goc, scores N float32)."""
    if isinstance(anh_hoac_mang, (str, os.PathLike)):
        source = str(anh_hoac_mang)
    elif isinstance(anh_hoac_mang, Image.Image):
        source = anh_hoac_mang.convert('RGB')
    else:
        arr = np.asarray(anh_hoac_mang)
        source = arr if la_bgr else Image.fromarray(arr)

    kw = dict(source=source, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, verbose=False)
    if device:
        kw['device'] = device
    res = model.predict(**kw)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    boxes = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32).reshape(-1, 4)
    scores = res.boxes.conf.detach().cpu().numpy().astype(np.float32).reshape(-1)
    return boxes, scores


def chay_ds(model, ds, imgsz=960, iou=0.6, conf=0.01, max_det=C.MAX_DET, device=None):
    out = {}
    dh = C.DongHo()
    for i, anh in enumerate(ds):
        out[anh] = du_doan_mot_anh(model, C.tuyet_doi(anh), imgsz=imgsz, iou=iou, conf=conf,
                                   max_det=max_det, device=device)
        if i % 50 == 0:
            print(f'  du doan {i}/{len(ds)}', flush=True)
    return out, dh() / max(len(ds), 1)


def train(a):
    import ultralytics
    from ultralytics import YOLO

    tr, va = kiem_tra_tap(a.ds_train, a.ds_val)
    tr_paths = chuan_bi_du_lieu_yolo(tr, 'train')
    va_paths = chuan_bi_du_lieu_yolo(va, 'val')
    f_yaml = tao_yaml_yolo(tr_paths, va_paths)

    os.makedirs(THU_MUC, exist_ok=True)
    run_root = os.path.join(C.KQ, 'runs_m3')
    run_name = 'm3_train'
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
        print(f'{TRAIN_KEY}: train {a.ds_train} ({len(tr)} anh), val {a.ds_val} ({len(va)} anh), '
              f'epochs={a.epochs}, imgsz={a.imgsz}, batch={a.batch}')
        model = YOLO(a.base_weights)
        _gan_backup_callback(model, run_dir, a.backup_dir)
        model.train(**_tham_so_train(f_yaml, a, run_root, run_name))

    actual_run_dir = str(getattr(getattr(model, 'trainer', None), 'save_dir', run_dir))
    chon = _chon_epoch_tot_nhat(actual_run_dir)
    w_dir = os.path.join(actual_run_dir, 'weights')
    if chon is not None:
        ep_tot, mp_yolo, ap50_yolo, src_best = chon
    else:
        ep_tot, mp_yolo, ap50_yolo, src_best = a.epochs, float('nan'), float('nan'), os.path.join(w_dir, 'best.pt')

    f_best = os.path.join(THU_MUC, 'm3_train_best.pt')
    f_last = os.path.join(THU_MUC, 'm3_train_last.pt')
    shutil.copy2(src_best, f_best)
    if os.path.isfile(os.path.join(w_dir, 'last.pt')):
        shutil.copy2(os.path.join(w_dir, 'last.pt'), f_last)

    # Do lai mAP50 / mAP50-95 tren val bang evaluator dung chung cua nhom (danh_gia.ap), tren anh goc
    G = _import_danh_gia()
    best_model = YOLO(f_best)
    pv, _ = chay_ds(best_model, va, imgsz=a.imgsz, iou=a.iou, conf=a.conf_du_doan, max_det=C.MAX_DET,
                    device=a.device)
    gts = G.lay_gt(va)
    ap50_chung = float(G.ap(pv, gts, 0.5))
    mp_chung = float(np.nanmean([G.ap(pv, gts, t) for t in np.arange(0.5, 0.96, 0.05)]))
    print(f'Da chon epoch {ep_tot} ({os.path.basename(src_best)}) -> {f_best} | '
          f'val YOLO mAP50-95={mp_yolo:.4f} | val chung mAP50={ap50_chung:.4f}, mAP50-95={mp_chung:.4f}')

    C.ghi_tham_so(
        TRAIN_KEY,
        epoch=int(ep_tot),
        trong_so=os.path.relpath(f_best, C.GOC).replace('\\', '/'),
        ds_train=a.ds_train,
        val=a.ds_val,
        so_anh_train=len(tr),
        so_anh_val=len(va),
        imgsz=int(a.imgsz),
        batch=int(a.batch),
        iou=float(a.iou),
        max_det=int(C.MAX_DET),
        conf_du_doan=float(a.conf_du_doan),
        epochs_da_chay=int(a.epochs),
        val_mAP50=round(ap50_chung, 4),
        val_mAP50_95=round(mp_chung, 4),
        val_yolo_mAP50=round(ap50_yolo, 4) if np.isfinite(ap50_yolo) else None,
        val_yolo_mAP50_95=round(mp_yolo, 4) if np.isfinite(mp_yolo) else None,
        ultralytics=getattr(ultralytics, '__version__', 'unknown'),
        git_commit=_git_commit(),
        seed=int(a.seed),
    )


def du_doan(a):
    ds = C.doc_ds(a.ds)
    model, meta = tai_mo_hinh(trong_so=a.trong_so, device=a.device)
    imgsz = a.imgsz if a.imgsz is not None else meta['imgsz']
    iou = a.iou if a.iou is not None else meta['iou']
    conf = a.conf if a.conf is not None else float(C.doc_tham_so().get(TRAIN_KEY, {}).get('conf_du_doan', 0.01))

    print(f"Du doan {MO_HINH} tren {a.ds}: {len(ds)} anh, trong_so={meta['trong_so']}, "
          f"imgsz={imgsz}, iou={iou}, conf={conf}")
    out, t = chay_ds(model, ds, imgsz=imgsz, iou=iou, conf=conf, max_det=meta['max_det'], device=a.device)
    C.luu_du_doan(C.ten_du_doan(MO_HINH, a.nhan, a.ds), out, mo_hinh=MO_HINH, ds=a.ds,
                  trong_so=meta['trong_so'], imgsz=imgsz, iou=iou, conf=conf, max_det=meta['max_det'],
                  giay_moi_anh=t)
    print(f'{len(ds)} anh, {t:.4f} giay/anh')


def cmd_anh(a):
    model, meta = tai_mo_hinh(trong_so=a.trong_so, device=a.device)
    conf = a.conf if a.conf is not None else float(C.doc_tham_so().get(MO_HINH, {}).get('nguong', 0.25))
    boxes, scores = du_doan_mot_anh(model, a.anh, imgsz=a.imgsz or meta['imgsz'], iou=a.iou or meta['iou'],
                                    conf=conf, max_det=meta['max_det'], device=a.device)
    print(f'{a.anh} | conf>={conf:.4f} -> {len(boxes)} con ga')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='lenh', required=True)

    p_tr = sub.add_parser('train')
    p_tr.add_argument('--ds_train', default='train')
    p_tr.add_argument('--ds_val', default='val')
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
    p_tr.set_defaults(func=train)

    p_pr = sub.add_parser('du_doan')
    p_pr.add_argument('--ds', default='val', help='val hoac test')
    p_pr.add_argument('--trong_so')
    p_pr.add_argument('--imgsz', type=int)
    p_pr.add_argument('--iou', type=float)
    p_pr.add_argument('--conf', type=float)
    p_pr.add_argument('--device', default='')
    p_pr.add_argument('--nhan', default='chinh')
    p_pr.set_defaults(func=du_doan)

    p_im = sub.add_parser('anh')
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
