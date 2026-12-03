# Đếm gà trong chuồng trên bộ PIO

Đồ án môn Thị giác máy tính. Cho một ảnh chụp từ camera trần chuồng gà thịt, đếm số con gà trong ảnh.

- **Cách đếm:** phát hiện từng con bằng bounding box, số gà = số hộp có độ tin cậy từ ngưỡng trở lên.
- **Ba mô hình so sánh:** M1 HOG + SVM, M2 Faster R-CNN, M3 YOLOv8n.
- **Chỉ số chính:** MAE số gà trên tập test. Chỉ số phụ: MAPE, độ lệch, Precision, Recall, mAP50, mAP50–95.
- **Dữ liệu:** chỉ dùng bộ PIO (gà thịt lông trắng, camera trần), giữ nguyên bản gốc của tác giả.

Thiết kế chi tiết, kết quả đầy đủ và hạn chế: [Pipeline.md](Pipeline.md). Quy ước dữ liệu, file dự đoán và cách chấm: [pipeline/README.md](pipeline/README.md).

## Kết quả

Cả ba mô hình train trên `train`, chọn tham số và ngưỡng trên `val`, test một lần trên `test` (203 ảnh).

| Mô hình           | Ngưỡng | MAE test | MAPE  | Độ lệch | Precision | Recall | mAP50 | mAP50–95 |
| ----------------- | ------ | -------- | ----- | ------- | --------- | ------ | ----- | -------- |
| M1 · HOG + SVM    | 0,229  | 70,23    | 66,1% | −14,58  | 0,542     | 0,508  | 0,500 | 0,194    |
| M2 · Faster R-CNN | 0,520  | 26,37    | 9,8%  | −14,54  | 0,927     | 0,869  | 0,879 | 0,582    |
| M3 · YOLOv8n      | 0,394  | **12,05** | **5,1%** | +0,41 | 0,936     | 0,938  | 0,963 | 0,702    |

MAE test theo mật độ:

|     | ≤ 100 con | 101–300 con | Trên 300 con |
| --- | --------- | ----------- | ------------ |
| M1  | 49,01     | 69,90       | 99,07        |
| M2  | 9,05      | 9,82        | 65,93        |
| M3  | 4,12      | 8,22        | 26,48        |

- M3 tốt nhất ở mọi chỉ số, M2 thứ hai, M1 kém xa.
- Cả ba sai nhiều nhất ở ảnh rất đông (trên 300 con) và gà tuần 1 (gà nhỏ).

Kết quả theo chuồng và tuần tuổi xem [Pipeline.md](Pipeline.md) mục 8. Số liệu gốc nằm trong `ket_qua/bao_cao/` và `ket_qua/tham_so.json`.

## Cấu trúc

| Thư mục / file | Nội dung |
| --- | --- |
| `Datasets/PIO/` | Bộ PIO bản gốc (không có trên GitHub, xem mục "Lấy dữ liệu") |
| `splits/` | Cách chia train/val/test đã khóa: `train.txt`, `val.txt`, `test.txt`; `pio_md5.txt` để kiểm tra ảnh; `chia_tap.json` lưu tham số chia và thông tin từng ảnh |
| `preprocessing/chia_tap.py` | Chia tập (đã chạy một lần, seed 0) |
| `preprocessing/tien_xu_ly.py` | Kiểm tra MD5, kiểm tra ảnh và nhãn, tính ngưỡng ảnh tối/mờ cho demo |
| `pipeline/cau_hinh.py` | Hàm dùng chung: đọc danh sách ảnh, đọc nhãn, lưu dự đoán, ghi tham số |
| `pipeline/danh_gia.py` | Chấm điểm chung cho cả ba mô hình: kiểm tra file dự đoán, chọn ngưỡng trên val, đo trên test |
| `pipeline/m1_cai_tien.py` | M1: HOG + đặc trưng sáng, màu HSV, `LinearSVC`, quét cửa sổ trượt, hard negative mining |
| `pipeline/m2_frcnn.py` | M2: Faster R-CNN ResNet-50 FPN (torchvision) |
| `pipeline/m3_yolo.py` | M3: YOLOv8n (ultralytics) |
| `m1_caitien_train.ipynb`, `colab_m3_train.ipynb` | Notebook train M1 và M3 (Colab) |
| `demo.py` | Giao diện Gradio: chọn mô hình, đưa ảnh vào, nhận số gà và ảnh có hộp |
| `ket_qua/` | `tham_so.json` (tham số, ngưỡng đã chọn), `bao_cao/` (kết quả test). Trọng số và file dự đoán không có trên GitHub |

## Dữ liệu

Bộ PIO: 1.487 ảnh 1920×1080 từ chuồng thương mại `C`, chuồng thử nghiệm `P` và 19 ảnh `K`; gà tuần tuổi 1–6; nhãn YOLO một lớp. Mỗi ảnh có từ 1 đến 1.151 con (trung vị 179).

Cách chia `train/val` có sẵn của tác giả **không dùng** vì 59/452 ảnh val trùng hệt ảnh train. Đồ án chia lại một lần (`preprocessing/chia_tap.py`, seed 0):

1. Gom ảnh gần giống thành nhóm (trùng MD5 hoặc tương quan ảnh xám 64×36 trên 0,85). Cả nhóm luôn vào cùng một tập.
2. Phân tầng theo chuồng–tuần, chia theo tỉ lệ mục tiêu 70/15/15. Ảnh `K` không có tuần nên vào hết train.
3. Kiểm tra: tương quan lớn nhất giữa hai tập đều dưới 0,85.

| Tập | Dùng để | Số ảnh | Số con | Con/ảnh (ít nhất / trung vị / nhiều nhất) |
| --- | --- | --- | --- | --- |
| `train` | Train cả ba mô hình | 1.076 | 232.642 | 1 / 177 / 1.151 |
| `val` | Chọn tham số và ngưỡng đếm | 208 | 47.063 | 3 / 179 / 941 |
| `test` | Đánh giá, chỉ chạy một lần | 203 | 47.578 | 2 / 192 / 923 |

Vì ảnh có tới 1.151 con, khi dự đoán phải cho phép ít nhất 1.500 hộp mỗi ảnh (`C.MAX_DET`).

## Thí nghiệm

| Thí nghiệm | Nội dung |
| --- | --- |
| **E1 – Kết quả chính** | Train trên `train`, chọn tham số và ngưỡng trên `val`, test một lần trên `test` |
| **E2 – Theo nhóm** | Chia kết quả test của E1 theo mật độ (≤ 100, 101–300, trên 300 con), chuồng, tuần tuổi |

Mọi bước dùng seed 0, mỗi mô hình train một lần. Ngưỡng đếm chọn bằng MAE nhỏ nhất trên val.

## Cài đặt

Python 3.11. M2, M3 cần card NVIDIA (CUDA 12.1).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available())"     # M2, M3: phai in True
```

`pandas` 2.2.3 và `scikit-learn` 1.6.1 được giữ ở bản cũ vì một số máy Windows chặn DLL của bản mới (lỗi `An Application Control policy has blocked this file`).

## Lấy dữ liệu

1. Tải bộ PIO tại https://doi.org/10.5281/zenodo.16686320 (không cần `Videos 2023.rar` và `0002.mp4`).
2. Giải nén, đổi tên thư mục `data` thành `PIO` rồi đặt vào `Datasets/`, sao cho có `Datasets/PIO/images/{train,val}` và `Datasets/PIO/labels/{train,val}`.
3. Kiểm tra:

```bash
python preprocessing/tien_xu_ly.py kiem_tra_md5   # phai in: GIONG BAN NHOM DA DUNG
python preprocessing/tien_xu_ly.py kiem_tra       # phai in: KHONG CO LOI
```

Không chạy lại `chia_tap.py`: chia lại thì tập test thay đổi, kết quả không so được nữa.

## Cách chạy

Mọi lệnh chạy từ thư mục gốc repo, bằng đường dẫn file (không dùng `python -m`).

**Train và dự đoán** (tham số đã chọn được ghi vào `ket_qua/tham_so.json`, dự đoán lưu ở `ket_qua/du_doan/`):

```bash
# M1
python pipeline/m1_cai_tien.py huan_luyen --C 0.1
python pipeline/m1_cai_tien.py du_doan --ds val --nhan chinh

# M2
python pipeline/m2_frcnn.py train
python pipeline/m2_frcnn.py du_doan --ds val

# M3
python pipeline/m3_yolo.py train
python pipeline/m3_yolo.py du_doan --ds val
```

**Chọn ngưỡng trên val, rồi test một lần** (ví dụ M3; M1, M2 đổi tên file và `--mo_hinh`):

```bash
python pipeline/danh_gia.py kiem_tra    --du_doan ket_qua/du_doan/m3_chinh_val.json
python pipeline/danh_gia.py chon_nguong --du_doan ket_qua/du_doan/m3_chinh_val.json --mo_hinh m3

python pipeline/m3_yolo.py du_doan --ds test
python pipeline/danh_gia.py do --du_doan ket_qua/du_doan/m3_chinh_test.json --mo_hinh m3 --nhom   # E1 + E2
python pipeline/danh_gia.py tong_hop                                                               # bang so sanh ba mo hinh
```

M1 dự đoán test cần thêm cờ `--danh_gia_cuoi`.

**Demo:** cần có trọng số trong `ket_qua/trong_so/` và ngưỡng trong `ket_qua/tham_so.json`.

```bash
python demo.py
```

Demo kiểm tra ảnh quá tối hoặc quá mờ, chạy mô hình đã chọn, vẽ hộp lên ảnh, hiện số gà và xuất kết quả ra JSON, CSV. Có thể đổi ngưỡng bằng thanh trượt và chạy cả thư mục ảnh.

## Tài liệu tham khảo

- Boniche và cộng sự (2026). PIO, A Large-Scale Dataset for Broiler Chicken Detection under Real Poultry Farming Conditions. _Scientific Data_.
- [PIO dataset – Zenodo](https://doi.org/10.5281/zenodo.16686320), CC BY 4.0.
- Dalal và Triggs (2005). Histograms of Oriented Gradients for Human Detection. _CVPR_.
- Ren và cộng sự (2015). Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. _NeurIPS_.
- Ultralytics YOLOv8.
