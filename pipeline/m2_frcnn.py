"""M2 - Faster R-CNN ResNet-50 FPN (muc 6 Pipeline.md), bai 1: chi PIO.

Cac lenh (chay tu thu muc goc CV_chicken, da activate .venv):
  train   [--epochs 20]                train tren goi_y_train_con, sau moi epoch do mAP50-95 tren goi_y_val,
                                       giu epoch tot nhat -> tham_so.json muc m2_train
  du_doan --ds goi_y_val | pio_test    du doan, luu ket_qua/du_doan/m2_chinh_{ds}.json
"""
import argparse
import os
import random

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import to_tensor

import cau_hinh as C

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
THU_MUC = os.path.join(C.TRONG_SO, 'm2')


# torch bat buoc dung lop Dataset cho DataLoader
class TapAnh(torch.utils.data.Dataset):
    def __init__(self, ds, tang_cuong):
        self.ds, self.tc = ds, tang_cuong
        self.mau = ColorJitter(brightness=.4, saturation=.9, hue=.05)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        p = self.ds[i]
        im = Image.open(C.tuyet_doi(p)).convert('RGB')
        W, H = im.size
        b = C.doc_gt(p, W, H)
        if self.tc:
            im = self.mau(im)
        x = to_tensor(im)
        # lat ngang, lat doc: doi toa do khung theo
        if self.tc and random.random() < .5:
            x = x.flip(2)
            b = np.c_[W - b[:, 2], b[:, 1], W - b[:, 0], b[:, 3]]
        if self.tc and random.random() < .5:
            x = x.flip(1)
            b = np.c_[b[:, 0], H - b[:, 3], b[:, 2], H - b[:, 1]]
        b = torch.tensor(np.asarray(b, np.float32).reshape(-1, 4))
        b[:, [0, 2]] = b[:, [0, 2]].clamp(0, W)
        b[:, [1, 3]] = b[:, [1, 3]].clamp(0, H)
        b = b[(b[:, 2] > b[:, 0] + 1) & (b[:, 3] > b[:, 1] + 1)]
        return x, dict(boxes=b, labels=torch.ones(len(b), dtype=torch.int64))


def gop(b):
    return tuple(zip(*b))


def iou_chia_nho(a, b, k=100):
    """IoU giua khung that va anchor, tinh tung nhom 100 khung that roi ghep lai (ket qua giong box_iou).
    Anh PIO ~1.000 con x ~130.000 anchor: tinh mot lan can 3-4 GB VRAM, de het bo nho card 6 GB."""
    if len(a) <= k:
        return box_iou(a, b)
    return torch.cat([box_iou(a[i:i + k], b) for i in range(0, len(a), k)])


def tao_mo_hinh(min_size, pretrained=True):
    m = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None,
        min_size=min_size, max_size=int(min_size * 1920 / 1080),
        box_detections_per_img=C.MAX_DET,   # bat buoc: mac dinh 100 se chan so ga
        rpn_post_nms_top_n_test=2000, rpn_pre_nms_top_n_test=4000,
        box_score_thresh=0.01)              # luu khung tu diem rat thap, nguong chon sau tren val
    # doi dau du doan 91 lop COCO thanh 2 lop: nen + ga
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    m.rpn.box_similarity = iou_chia_nho
    return m.to(DEV)


@torch.no_grad()
def chay(m, ds):
    m.eval()
    out = {}
    dh = C.DongHo()
    for i, p in enumerate(ds):
        x = to_tensor(Image.open(C.tuyet_doi(p)).convert('RGB')).to(DEV)
        with torch.autocast(DEV, enabled=DEV == 'cuda'):
            r = m([x])[0]
        # torchvision tu doi khung ve kich thuoc anh goc
        out[p] = (r['boxes'].float().cpu().numpy(), r['scores'].float().cpu().numpy())
        if i % 50 == 0:
            print(f'  du doan {i}/{len(ds)}', flush=True)
    return out, dh() / max(len(ds), 1)


def khong_lan_test(ds, ten):
    lan = set(ds) & set(C.doc_ds('pio_test'))
    if lan:
        raise SystemExit(f'{ten} co {len(lan)} anh test. Khong duoc dung anh test truoc buoc test cuoi.')


def train(a):
    import danh_gia as G
    random.seed(0)
    torch.manual_seed(0)
    tr = C.doc_ds(a.ds_train)
    va = C.doc_ds(a.ds_val)
    khong_lan_test(tr, a.ds_train)
    khong_lan_test(va, a.ds_val)
    ten, epochs = 'm2_train', a.epochs
    print(f'{ten}: train {a.ds_train} {len(tr)} anh, val {len(va)} anh, {epochs} epoch, canh ngan {a.min_size}, {DEV}')

    m = tao_mo_hinh(a.min_size)
    dl = torch.utils.data.DataLoader(TapAnh(tr, True), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                                     collate_fn=gop, persistent_workers=a.workers > 0)
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.005, momentum=0.9, weight_decay=5e-4)
    # giam lr 10 lan o 70% va 90% so epoch
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, [int(epochs * .7), int(epochs * .9)], 0.1)
    scaler = torch.amp.GradScaler(enabled=DEV == 'cuda')
    gts = G.lay_gt(va)
    os.makedirs(THU_MUC, exist_ok=True)
    f_best = os.path.join(THU_MUC, f'{ten}_best.pt')
    f_last = os.path.join(THU_MUC, f'{ten}_last.pt')

    tot_nhat, ep_tot = -1, 0
    for ep in range(1, epochs + 1):
        m.train()
        dh, tong, oom = C.DongHo(), 0.0, 0
        for it, (x, y) in enumerate(dl):
            x = [i.to(DEV) for i in x]
            y = [{k: v.to(DEV) for k, v in t.items()} for t in y]
            try:
                with torch.autocast(DEV, enabled=DEV == 'cuda'):
                    L = sum(m(x, y).values())
                opt.zero_grad()
                scaler.scale(L).backward()
                scaler.step(opt)
                scaler.update()
                tong += float(L)
            except torch.cuda.OutOfMemoryError:
                # anh qua dong lam het VRAM: bo qua buoc nay, dem so lan
                oom += 1
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            if it % 100 == 0:
                print(f'  ep {ep} it {it}/{len(dl)} loss {tong / (it + 1):.3f} oom {oom} {dh()}s', flush=True)
        sch.step()
        vram = torch.cuda.max_memory_allocated() / 1e9 if DEV == 'cuda' else 0
        msg = f'EPOCH {ep}/{epochs} loss {tong / len(dl):.3f} oom {oom} {dh()}s vram {vram:.1f}GB'
        # do tren val (khong hoc tu val), giu epoch tot nhat
        pv, _ = chay(m, va)
        ap50 = G.ap(pv, gts, .5)
        mp = float(np.nanmean([G.ap(pv, gts, t) for t in np.arange(.5, .96, .05)]))
        msg += f' | val mAP50 {ap50:.3f} mAP50-95 {mp:.3f}'
        if mp > tot_nhat:
            tot_nhat, ep_tot = mp, ep
            torch.save(m.state_dict(), f_best)
            msg += ' (tot nhat)'
        print(msg, flush=True)
        if oom > len(dl) * .05:
            print('!!! CANH BAO: hon 5% buoc bi het bo nho GPU. Giam --min_size hoac --batch.')
    torch.save(m.state_dict(), f_last)
    print('Da luu', f_last)

    C.ghi_tham_so(ten, epoch=ep_tot, trong_so=os.path.relpath(f_best, C.GOC).replace('\\', '/'),
                  ds_train=a.ds_train, val=a.ds_val, min_size=a.min_size, batch=a.batch,
                  epochs_da_chay=epochs, val_mAP50_95=round(tot_nhat, 4))


def du_doan(a):
    ts = C.doc_tham_so()
    f = a.trong_so or ts.get('m2_train', {}).get('trong_so')
    if not f:
        raise SystemExit('Chua co trong so. Chay train truoc hoac truyen --trong_so.')
    m = tao_mo_hinh(a.min_size, pretrained=False)
    m.load_state_dict(torch.load(C.tuyet_doi(f), map_location=DEV, weights_only=True))
    ds = C.doc_ds(a.ds)
    print(f'Du doan {a.ds}: {len(ds)} anh, trong so {f}')
    out, t = chay(m, ds)
    C.luu_du_doan(C.ten_du_doan('m2', a.nhan, a.ds), out, mo_hinh='m2', ds=a.ds, trong_so=f,
                  min_size=a.min_size, giay_moi_anh=t)
    print(f'{len(ds)} anh, {t:.3f} giay/anh')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('lenh', choices=['train', 'du_doan'])
    p.add_argument('--ds_train', default='goi_y_train_con')
    p.add_argument('--ds_val', default='goi_y_val')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--min_size', type=int, default=540)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--trong_so', help='mac dinh lay tu tham_so.json muc m2_train')
    p.add_argument('--ds', default='goi_y_val', help='du_doan: goi_y_val hoac pio_test')
    p.add_argument('--nhan', default='chinh')
    a = p.parse_args()
    {'train': train, 'du_doan': du_doan}[a.lenh](a)
