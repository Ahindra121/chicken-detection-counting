"""Demo Gradio cuc bo cho Bai 1 - Phat hien va dem ga (M1, M2, M3).

Chay tu thu muc goc du an (da activate .venv):
    python demo.py
"""
import collections
import csv
import gc
import glob
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
import uuid

import numpy as np
from PIL import Image, ImageDraw

GOC = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.join(GOC, 'pipeline')
if PIPELINE_DIR not in sys.path:
    sys.path.insert(0, PIPELINE_DIR)

import cau_hinh as C  # noqa: E402

DEMO_DIR = os.path.join(C.KQ, 'demo')
os.makedirs(DEMO_DIR, exist_ok=True)

TEN_MO_HINH = {
    'm3': 'M3 · YOLOv8n',
    'm2': 'M2 · Faster R-CNN',
    'm1': 'M1 · HOG + SVM',
}

THU_TU_MO_HINH = ('m3', 'm2', 'm1')

_LOADED = {'ma': None, 'trong_so': None, 'model': None, 'meta': None}
_MODEL_LOCK = threading.Lock()
_RAW_CACHE = collections.OrderedDict()
_MAX_CACHE = 16


def _tim_module_m1():
    files = sorted(glob.glob(os.path.join(PIPELINE_DIR, 'm1_*.py')))
    return files[0] if files else None


def _tim_trong_so(ma, ts):
    train_key = f'{ma}_train'
    p = ts.get(train_key, {}).get('trong_so')
    if p and os.path.isfile(C.tuyet_doi(p)):
        return p

    if ma == 'm3':
        mac_dinh = os.path.join('ket_qua', 'trong_so', 'm3', 'm3_chinh_best.pt')
        if os.path.isfile(C.tuyet_doi(mac_dinh)):
            return mac_dinh
    elif ma == 'm2':
        mac_dinh = os.path.join('ket_qua', 'trong_so', 'm2', 'm2_train_best.pt')
        if os.path.isfile(C.tuyet_doi(mac_dinh)):
            return mac_dinh
    elif ma == 'm1':
        d = os.path.join(C.TRONG_SO, 'm1')
        if os.path.isdir(d):
            for ext in ('*.pkl', '*.joblib'):
                cand = sorted(glob.glob(os.path.join(d, ext)))
                if cand:
                    return os.path.relpath(cand[0], C.GOC).replace('\\', '/')
    return None


def trang_thai_mo_hinh():
    """Kiem tra tung mo hinh (m3, m2, m1): da co code, trong so va nguong trong tham_so.json chua."""
    ts = C.doc_tham_so()
    out = {}
    for ma in THU_TU_MO_HINH:
        thieu = []
        if ma == 'm1' and _tim_module_m1() is None:
            thieu.append('chua co code pipeline/m1_*.py')
        f_w = _tim_trong_so(ma, ts)
        if not f_w:
            thieu.append(f'chua co trong so trong ket_qua/trong_so/{ma}/')
        nguong = ts.get(ma, {}).get('nguong')
        if nguong is None:
            thieu.append(f'chua co nguong "{ma}" trong tham_so.json')

        san_sang = len(thieu) == 0
        out[ma] = {
            'ma': ma,
            'ten': TEN_MO_HINH[ma],
            'san_sang': san_sang,
            'trong_so': f_w,
            'nguong': float(nguong) if nguong is not None else None,
            'thieu': thieu,
            'nhan_ui': f'{TEN_MO_HINH[ma]} (San sang)' if san_sang else f'{TEN_MO_HINH[ma]} (Chua san sang)',
        }
    return out


def _giai_phong_model():
    if _LOADED['model'] is not None:
        _LOADED['model'] = None
        _LOADED['meta'] = None
        _LOADED['ma'] = None
        _LOADED['trong_so'] = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _nap_mo_hinh(ma, info):
    if not info['san_sang']:
        raise RuntimeError(f"{info['ten']} chua san sang: {', '.join(info['thieu'])}")
    if _LOADED['ma'] == ma and _LOADED['trong_so'] == info['trong_so'] and _LOADED['model'] is not None:
        return _LOADED['model'], _LOADED['meta']

    _giai_phong_model()
    if ma == 'm3':
        import m3_yolo

        model, meta = m3_yolo.tai_mo_hinh('chinh', trong_so=info['trong_so'])
    elif ma == 'm2':
        import torch
        import m2_frcnn

        ts = C.doc_tham_so().get('m2_train', {})
        min_size = int(ts.get('min_size', 540))
        model = m2_frcnn.tao_mo_hinh(min_size, pretrained=False)
        state = torch.load(C.tuyet_doi(info['trong_so']), map_location=m2_frcnn.DEV, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        meta = {'min_size': min_size, 'device': m2_frcnn.DEV}
    elif ma == 'm1':
        f_m1 = _tim_module_m1()
        if f_m1 is None:
            raise RuntimeError('Chua co code M1 trong pipeline/m1_*.py')
        spec = importlib.util.spec_from_file_location('m1_module', f_m1)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, 'tai_mo_hinh') or not hasattr(mod, 'du_doan_mot_anh'):
            raise RuntimeError(f'{os.path.basename(f_m1)} can co ham tai_mo_hinh va du_doan_mot_anh.')
        model, meta = mod.tai_mo_hinh(trong_so=info['trong_so'])
        meta = dict(meta or {}, _mod=mod)
    else:
        raise ValueError(f'Ma mo hinh khong hop le: {ma}')

    _LOADED.update({'ma': ma, 'trong_so': info['trong_so'], 'model': model, 'meta': meta})
    return model, meta


def _chay_raw(ma, info, pil_img):
    """Chay mo hinh 1 lan tren nguyen anh (co cache + khoa VRAM de tranh nap 2 model cung luc)."""
    rgb = pil_img.convert('RGB')
    h_img = hashlib.sha256(rgb.tobytes() + f'{rgb.size}'.encode()).hexdigest()[:16]
    cache_key = (ma, info['trong_so'], h_img)

    with _MODEL_LOCK:
        if cache_key in _RAW_CACHE:
            _RAW_CACHE.move_to_end(cache_key)
            return _RAW_CACHE[cache_key]

        model, meta = _nap_mo_hinh(ma, info)
        t0 = time.time()
        if ma == 'm3':
            import m3_yolo

            boxes, scores = m3_yolo.du_doan_mot_anh(
                model,
                rgb,
                imgsz=meta['imgsz'],
                iou=meta['iou'],
                conf=0.01,
                max_det=meta['max_det'],
                clahe=meta['clahe'],
            )
        elif ma == 'm2':
            import torch
            import m2_frcnn
            from torchvision.transforms.functional import to_tensor

            x = to_tensor(rgb).to(m2_frcnn.DEV)
            with torch.no_grad(), torch.autocast(m2_frcnn.DEV, enabled=m2_frcnn.DEV == 'cuda'):
                r = model([x])[0]
            boxes = r['boxes'].float().cpu().numpy().reshape(-1, 4)
            scores = r['scores'].float().cpu().numpy().reshape(-1)
        elif ma == 'm1':
            boxes, scores = meta['_mod'].du_doan_mot_anh(model, rgb)
            boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
            scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        else:
            raise ValueError(f'Ma mo hinh khong hop le: {ma}')

        dt = round(time.time() - t0, 3)
        val = (boxes, scores, dt)
        _RAW_CACHE[cache_key] = val
        if len(_RAW_CACHE) > _MAX_CACHE:
            _RAW_CACHE.popitem(last=False)
        return val


def kiem_tra_chat_luong(pil_img):
    """B2: resize rong 960, do do sang trung binh va phuong sai Laplacian theo tham_so.json['anh']."""
    import cv2

    rgb = np.asarray(pil_img.convert('RGB'))
    h, w = rgb.shape[:2]
    if w != 960:
        nh = max(1, round(h * 960 / w))
        rgb_960 = cv2.resize(rgb, (960, nh), interpolation=cv2.INTER_AREA)
    else:
        rgb_960 = rgb
    gray = cv2.cvtColor(rgb_960, cv2.COLOR_RGB2GRAY)
    do_sang = float(gray.mean())
    do_net = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    anh_cfg = C.doc_tham_so().get('anh', {})
    nguong_toi = float(anh_cfg.get('toi', 58.6137))
    nguong_mo = float(anh_cfg.get('mo', 436.4118))

    loi = []
    if do_sang < nguong_toi:
        loi.append(f'anh qua toi (do sang {do_sang:.1f} < {nguong_toi:.1f})')
    if do_net < nguong_mo:
        loi.append(f'anh qua mo (do net Laplacian {do_net:.1f} < {nguong_mo:.1f})')
    return {
        'hop_le': len(loi) == 0,
        'do_sang': round(do_sang, 2),
        'do_net': round(do_net, 2),
        'nguong_toi': round(nguong_toi, 2),
        'nguong_mo': round(nguong_mo, 2),
        'ly_do': '; '.join(loi),
    }


def ve_khung(pil_img, boxes, scores, hien_diem=False):
    """B5: Ve khung manh quanh tung con ga; mac dinh an chu diem tin cay de tranh che ga."""
    img = pil_img.convert('RGB').copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    do_day = max(2, round(max(w, h) / 900))
    for (x1, y1, x2, y2), sc in zip(boxes, scores):
        draw.rectangle([float(x1), float(y1), float(x2), float(y2)], outline=(0, 230, 80), width=do_day)
        if hien_diem:
            draw.text((float(x1) + 2, max(0.0, float(y1) - 12)), f'{float(sc):.2f}', fill=(255, 240, 0))
    return img


def xuat_ket_qua(ban_ghi, tien_to='demo'):
    """Xuat ket qua JSON va CSV vao ket_qua/demo/ (ten duy nhat tranh ghi de)."""
    ts_str = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    f_json = os.path.join(DEMO_DIR, f'{tien_to}_{ts_str}.json')
    f_csv = os.path.join(DEMO_DIR, f'{tien_to}_{ts_str}.csv')

    with open(f_json, 'w', encoding='utf-8') as h:
        json.dump(ban_ghi, h, indent=2, ensure_ascii=False)

    with open(f_csv, 'w', newline='', encoding='utf-8') as h:
        w = csv.writer(h)
        w.writerow(['anh', 'mo_hinh', 'trang_thai', 'so_ga', 'nguong', 'do_sang', 'do_net', 'box_id',
                     'x1', 'y1', 'x2', 'y2', 'rong', 'cao', 'do_tin_cay'])
        for rec in ban_ghi:
            base_cols = [
                rec['anh'], rec['mo_hinh'], rec['trang_thai'], rec['so_ga'],
                rec['nguong'], rec['do_sang'], rec['do_net'],
            ]
            if not rec['khung']:
                w.writerow(base_cols + ['', '', '', '', '', '', '', ''])
            else:
                for idx, bx in enumerate(rec['khung'], start=1):
                    w.writerow(base_cols + [
                        idx, bx['x1'], bx['y1'], bx['x2'], bx['y2'],
                        bx['rong'], bx['cao'], bx['do_tin_cay'],
                    ])
    return f_json, f_csv


def _dong_goi_ban_ghi(ten_anh, ma, nguong, chat_luong, boxes, scores, giay):
    khung = []
    for (x1, y1, x2, y2), sc in zip(boxes, scores):
        x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        khung.append({
            'x1': round(x1, 1),
            'y1': round(y1, 1),
            'x2': round(x2, 1),
            'y2': round(y2, 1),
            'rong': round(max(0.0, x2 - x1), 1),
            'cao': round(max(0.0, y2 - y1), 1),
            'do_tin_cay': round(float(sc), 4),
        })
    return {
        'anh': ten_anh,
        'mo_hinh': ma,
        'trang_thai': 'hop_le' if chat_luong['hop_le'] else f"loi: {chat_luong['ly_do']}",
        'so_ga': len(khung) if chat_luong['hop_le'] else 0,
        'nguong': round(float(nguong), 4),
        'do_sang': chat_luong['do_sang'],
        'do_net': chat_luong['do_net'],
        'giay': giay,
        'khung': khung,
    }


def chay_mot_anh(pil_img, ma, nguong, hien_diem, bo_qua_check_anh):
    if pil_img is None:
        return None, 'Vui long chon anh.', None, None
    tt = trang_thai_mo_hinh()
    info = tt.get(ma)
    if not info or not info['san_sang']:
        ly_do = ', '.join(info['thieu']) if info else 'khong ro'
        return None, f'{TEN_MO_HINH.get(ma, ma)} chua san sang ({ly_do}).', None, None

    cl = kiem_tra_chat_luong(pil_img)
    if not cl['hop_le'] and not bo_qua_check_anh:
        msg = (
            f"LOI CHAT LUONG ANH: {cl['ly_do']}.\n"
            f"(Do sang={cl['do_sang']} >= {cl['nguong_toi']} | Do net={cl['do_net']} >= {cl['nguong_mo']})"
        )
        return pil_img, msg, None, None

    boxes_raw, scores_raw, dt = _chay_raw(ma, info, pil_img)
    keep = scores_raw >= float(nguong)
    boxes = boxes_raw[keep]
    scores = scores_raw[keep]
    anh_ve = ve_khung(pil_img, boxes, scores, hien_diem=hien_diem)

    cl_rec = dict(cl)
    if not cl_rec['hop_le'] and bo_qua_check_anh:
        cl_rec['hop_le'] = True
    rec = _dong_goi_ban_ghi('anh_don', ma, nguong, cl_rec, boxes, scores, dt)
    f_json, f_csv = xuat_ket_qua([rec], tien_to=f'{ma}_anh_don')

    canh_bao = f" | Canh bao chat luong: {cl['ly_do']}" if not cl['hop_le'] else ''
    msg = (
        f"Mo hinh: {info['ten']} | So ga dem duoc: {len(boxes)} con | "
        f"Nguong: {float(nguong):.4f} | Thoi gian: {dt:.3f}s\n"
        f"Chat luong anh: Do sang={cl['do_sang']} (nguong >={cl['nguong_toi']}), "
        f"Do net={cl['do_net']} (nguong >={cl['nguong_mo']}){canh_bao}"
    )
    return anh_ve, msg, f_json, f_csv


def chay_nhieu_anh(files, dir_files, ma, nguong, hien_diem, bo_qua_check_anh):
    ds_raw = list(files or []) + list(dir_files or [])
    duoi_hop_le = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    ds_paths = []
    da_thay = set()
    for f in ds_raw:
        p = f if isinstance(f, str) else getattr(f, 'name', str(f))
        if p and p.lower().endswith(duoi_hop_le) and p not in da_thay:
            da_thay.add(p)
            ds_paths.append(p)

    if not ds_paths:
        return [], [], 'Vui long chon it nhat 1 anh (.jpg, .png) hoac thu muc chua anh.', None, None
    tt = trang_thai_mo_hinh()
    info = tt.get(ma)
    if not info or not info['san_sang']:
        ly_do = ', '.join(info['thieu']) if info else 'khong ro'
        return [], [], f'{TEN_MO_HINH.get(ma, ma)} chua san sang ({ly_do}).', None, None

    gallery, bang, ban_ghi = [], [], []
    tong_ga = 0
    for p in ds_paths:
        ten = os.path.basename(p)
        try:
            pil_img = Image.open(p).convert('RGB')
        except Exception as e:
            bang.append([ten, f'Loi doc anh: {e}', 0, '-', '-', '-'])
            continue

        cl = kiem_tra_chat_luong(pil_img)
        if not cl['hop_le'] and not bo_qua_check_anh:
            rec = _dong_goi_ban_ghi(ten, ma, nguong, cl, np.zeros((0, 4)), np.zeros(0), 0.0)
            ban_ghi.append(rec)
            bang.append([ten, f"Loi: {cl['ly_do']}", 0, cl['do_sang'], cl['do_net'], 0.0])
            continue

        boxes_raw, scores_raw, dt = _chay_raw(ma, info, pil_img)
        keep = scores_raw >= float(nguong)
        boxes = boxes_raw[keep]
        scores = scores_raw[keep]
        anh_ve = ve_khung(pil_img, boxes, scores, hien_diem=hien_diem)
        gallery.append((anh_ve, f'{ten}: {len(boxes)} con'))

        cl_rec = dict(cl)
        if not cl_rec['hop_le'] and bo_qua_check_anh:
            cl_rec['hop_le'] = True
        rec = _dong_goi_ban_ghi(ten, ma, nguong, cl_rec, boxes, scores, dt)
        ban_ghi.append(rec)
        tong_ga += len(boxes)
        trang_thai = 'Hop le' if cl['hop_le'] else f"Bo qua check ({cl['ly_do']})"
        bang.append([ten, trang_thai, len(boxes), cl['do_sang'], cl['do_net'], dt])

    f_json, f_csv = xuat_ket_qua(ban_ghi, tien_to=f'{ma}_hang_loat')
    msg = f"Da xu ly {len(ban_ghi)} anh bang {info['ten']} | Tong so ga hop le: {tong_ga} con"
    return gallery, bang, msg, f_json, f_csv


def _cap_nhat_khi_doi_mo_hinh(ma):
    import gradio as gr

    tt = trang_thai_mo_hinh()
    info = tt[ma]
    if info['san_sang']:
        th = info['nguong']
        min_v, max_v, step_v = (-2.0, 2.0, 0.01) if ma == 'm1' else (0.01, 0.99, 0.005)
        ghi_chu = (
            f"**Dang chon:** {info['ten']} | Trong so: `{info['trong_so']}` | "
            f"Nguong toi uu tren val: **{th:.4f}**"
        )
        return (
            gr.update(value=th, minimum=min_v, maximum=max_v, step=step_v, interactive=True),
            ghi_chu,
            gr.update(interactive=True),
            gr.update(interactive=True),
        )

    ghi_chu = (
        f"**{info['ten']} dang bi vo hieu hoa:** " + '; '.join(info['thieu']) +
        '. Hay train + chay `chon_nguong` hoac chep trong so vao `ket_qua/trong_so/`.'
    )
    return (
        gr.update(interactive=False),
        ghi_chu,
        gr.update(interactive=False),
        gr.update(interactive=False),
    )


def _lam_moi_trang_thai(ma_hien_tai):
    import gradio as gr

    tt = trang_thai_mo_hinh()
    choices = [(tt[m]['nhan_ui'], m) for m in THU_TU_MO_HINH]
    if ma_hien_tai not in tt or not tt[ma_hien_tai]['san_sang']:
        ma_moi = next((m for m in THU_TU_MO_HINH if tt[m]['san_sang']), 'm3')
    else:
        ma_moi = ma_hien_tai
    sl, note, btn1, btn2 = _cap_nhat_khi_doi_mo_hinh(ma_moi)
    return gr.update(choices=choices, value=ma_moi), sl, note, btn1, btn2


def tao_ung_dung():
    import gradio as gr

    tt = trang_thai_mo_hinh()
    choices = [(tt[m]['nhan_ui'], m) for m in THU_TU_MO_HINH]
    mac_dinh = next((m for m in THU_TU_MO_HINH if tt[m]['san_sang']), 'm3')
    info_bd = tt[mac_dinh]
    th_bd = info_bd['nguong'] if info_bd['nguong'] is not None else 0.25
    san_sang_bd = info_bd['san_sang']

    ghi_chu_bd = (
        f"**Dang chon:** {info_bd['ten']} | Trong so: `{info_bd['trong_so']}` | "
        f"Nguong toi uu tren val: **{th_bd:.4f}**"
        if san_sang_bd
        else f"**{info_bd['ten']} dang bi vo hieu hoa:** {'; '.join(info_bd['thieu'])}"
    )

    with gr.Blocks(title='Demo Phat Hien & Dem Ga (PIO)') as app:
        gr.Markdown(
            '# Demo Phát Hiện và Đếm Gà (Bộ PIO)\n'
            'Chọn mô hình đã có trọng số để thử nghiệm. Mô hình chưa train xong sẽ tự động bị vô hiệu hóa.'
        )
        with gr.Row():
            chon_mh = gr.Radio(
                choices=choices,
                value=mac_dinh,
                label='Chọn mô hình (M3 mặc định)',
                scale=3,
            )
            btn_refresh = gr.Button('Làm mới trạng thái mô hình', scale=1)

        trang_thai_md = gr.Markdown(ghi_chu_bd)

        with gr.Row():
            slider_nguong = gr.Slider(
                minimum=-2.0 if mac_dinh == 'm1' else 0.01,
                maximum=2.0 if mac_dinh == 'm1' else 0.99,
                value=th_bd,
                step=0.005,
                label='Ngưỡng tin cậy (mặc định lấy từ tham_so.json)',
                interactive=san_sang_bd,
            )
            cb_hien_diem = gr.Checkbox(
                value=False,
                label='Hiện điểm tin cậy trên khung (khuyên tắt với ảnh đông gà)',
            )
            cb_bo_qua_check = gr.Checkbox(
                value=False,
                label='Bỏ qua cảnh báo ảnh quá tối / quá mờ',
            )

        with gr.Tab('1. Thử 1 ảnh'):
            with gr.Row():
                inp_img = gr.Image(type='pil', label='Ảnh chuồng gà (.jpg, .png)')
                out_img = gr.Image(type='pil', label='Kết quả khoanh khung')
            btn_run_one = gr.Button('Đếm gà trên ảnh', variant='primary', interactive=san_sang_bd)
            out_msg_one = gr.Textbox(label='Thông tin kết quả', lines=2)
            with gr.Row():
                out_json_one = gr.File(label='Tải JSON')
                out_csv_one = gr.File(label='Tải CSV')

        with gr.Tab('2. Chạy nhiều ảnh / cả thư mục'):
            with gr.Row():
                inp_files = gr.File(
                    file_count='multiple',
                    file_types=['image'],
                    label='Chọn nhiều ảnh (.jpg, .png)',
                )
                inp_dir = gr.File(
                    file_count='directory',
                    label='Hoặc chọn cả thư mục ảnh',
                )
            btn_run_batch = gr.Button('Chạy hàng loạt', variant='primary', interactive=san_sang_bd)
            out_msg_batch = gr.Textbox(label='Tổng hợp', lines=1)
            out_gallery = gr.Gallery(label='Ảnh đã khoanh khung', columns=3)
            out_table = gr.Dataframe(
                headers=['Ảnh', 'Trạng thái', 'Số gà', 'Độ sáng', 'Độ nét', 'Giây'],
                label='Bảng kết quả từng ảnh',
            )
            with gr.Row():
                out_json_batch = gr.File(label='Tải JSON tổng hợp')
                out_csv_batch = gr.File(label='Tải CSV tổng hợp')

        chon_mh.change(
            fn=_cap_nhat_khi_doi_mo_hinh,
            inputs=[chon_mh],
            outputs=[slider_nguong, trang_thai_md, btn_run_one, btn_run_batch],
        )
        btn_refresh.click(
            fn=_lam_moi_trang_thai,
            inputs=[chon_mh],
            outputs=[chon_mh, slider_nguong, trang_thai_md, btn_run_one, btn_run_batch],
        )

        btn_run_one.click(
            fn=chay_mot_anh,
            inputs=[inp_img, chon_mh, slider_nguong, cb_hien_diem, cb_bo_qua_check],
            outputs=[out_img, out_msg_one, out_json_one, out_csv_one],
            concurrency_id='gpu_infer',
            concurrency_limit=1,
        )
        slider_nguong.release(
            fn=chay_mot_anh,
            inputs=[inp_img, chon_mh, slider_nguong, cb_hien_diem, cb_bo_qua_check],
            outputs=[out_img, out_msg_one, out_json_one, out_csv_one],
            concurrency_id='gpu_infer',
            concurrency_limit=1,
        )
        btn_run_batch.click(
            fn=chay_nhieu_anh,
            inputs=[inp_files, inp_dir, chon_mh, slider_nguong, cb_hien_diem, cb_bo_qua_check],
            outputs=[out_gallery, out_table, out_msg_batch, out_json_batch, out_csv_batch],
            concurrency_id='gpu_infer',
            concurrency_limit=1,
        )
    return app


if __name__ == '__main__':
    tao_ung_dung().launch()
