# Phát hiện và đếm gà trong chuồng nuôi từ ảnh camera trần

**Trường Đại học Công nghệ Thông tin – Đại học Quốc gia Thành phố Hồ Chí Minh**<br>
Khoa Khoa học Máy tính<br>
Đồ án cuối kì môn Nhập môn Thị giác máy tính, mã lớp CS231.R11

**Sinh viên thực hiện:**

- Nguyễn Tuấn Kiệt (M3 · YOLOv8n)
- Cao Hoàng Phúc (M2 · Faster R-CNN)
- Trần Ngọc Duy (M1 · HOG + SVM)

## Giới thiệu

Chương trình nhận một ảnh chụp từ camera trần chuồng gà, khoanh từng con gà bằng hộp giới hạn rồi đếm số hộp để ra số gà. Đồ án so sánh ba mô hình trên bộ dữ liệu PIO (1487 ảnh):

| Mô hình           | Hướng tiếp cận                   | Code                      |
| ----------------- | -------------------------------- | ------------------------- |
| M1 · HOG + SVM    | Truyền thống, đặc trưng thủ công | `pipeline/m1_cai_tien.py` |
| M2 · Faster R-CNN | Học sâu, hai giai đoạn           | `pipeline/m2_frcnn.py`    |
| M3 · YOLOv8n      | Học sâu, một giai đoạn           | `pipeline/m3_yolo.py`     |

## Kết quả

Trên tập test (203 ảnh, 47578 con gà):

| Mô hình           | MAE       | MAPE     | Precision | Recall    | mAP50     |
| ----------------- | --------- | -------- | --------- | --------- | --------- |
| M1 · HOG + SVM    | 70.23     | 66.1%    | 0.542     | 0.508     | 0.500     |
| M2 · Faster R-CNN | 26.37     | 9.8%     | 0.927     | 0.869     | 0.879     |
| **M3 · YOLOv8n**  | **12.05** | **5.1%** | **0.936** | **0.938** | **0.963** |

MAE là số con đếm sai trung bình mỗi ảnh. Kết quả đầy đủ xem [Pipeline.md](Pipeline.md).

## Cài đặt

Cần Python 3.11. Các lệnh trong file này viết cho Windows và chạy từ thư mục gốc của repo.

```bash
git clone https://github.com/Ahindra121/chicken-detection-counting.git
cd chicken-detection-counting
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

## Chạy demo

Tải trọng số ở mục [Releases](https://github.com/Ahindra121/chicken-detection-counting/releases/tag/v1.0) và đặt như sau. Có thể chỉ tải M3, mô hình thiếu trọng số sẽ bị khóa trên giao diện.

```
ket_qua/trong_so/
├── m1/m1_cai_tien.npz
├── m2/m2_train_best.pt
└── m3/m3_train_best.pt
```

Sau đó chạy:

```bash
python demo.py
```

Mở địa chỉ hiện trong terminal (thường là http://127.0.0.1:7860), chọn mô hình, đưa ảnh vào và bấm **Đếm gà trên ảnh**. Demo không cần card NVIDIA và không cần tải bộ dữ liệu.

## Chạy lại thí nghiệm

**1. Lấy dữ liệu.** Tải bộ PIO tại [Zenodo](https://doi.org/10.5281/zenodo.16686320), giải nén, đổi tên thư mục `data` thành `PIO` và đặt vào `Datasets/`, để có `Datasets/PIO/images` và `Datasets/PIO/labels`. Kiểm tra lại:

```bash
python preprocessing/tien_xu_ly.py kiem_tra_md5   # phai in: GIONG BAN NHOM DA DUNG
```

Ảnh đã được chia sẵn trong `splits/`: train 1076 ảnh, val 208 ảnh, test 203 ảnh.

**2. Train, chọn ngưỡng và đánh giá.** Ví dụ với M3 (train cần card NVIDIA hoặc Google Colab):

```bash
python pipeline/m3_yolo.py train
python pipeline/m3_yolo.py du_doan --ds val
python pipeline/danh_gia.py chon_nguong --du_doan ket_qua/du_doan/m3_chinh_val.json --mo_hinh m3
python pipeline/m3_yolo.py du_doan --ds test
python pipeline/danh_gia.py do --du_doan ket_qua/du_doan/m3_chinh_test.json --mo_hinh m3 --nhom
```

Đã tải trọng số thì bỏ qua lệnh `train`. M2 chạy tương tự với `m2_frcnn.py`, đổi `m3` thành `m2`. M1 có lệnh hơi khác:

```bash
python pipeline/m1_cai_tien.py huan_luyen --C 0.1
python pipeline/m1_cai_tien.py du_doan --ds val --nhan chinh
python pipeline/danh_gia.py chon_nguong --du_doan ket_qua/du_doan/m1_chinh_val.json --mo_hinh m1
python pipeline/m1_cai_tien.py du_doan --ds test --nhan chinh --danh_gia_cuoi
python pipeline/danh_gia.py do --du_doan ket_qua/du_doan/m1_chinh_test.json --mo_hinh m1 --nhom
```

## Các thư mục

| Thư mục          | Nội dung                                                                               |
| ---------------- | -------------------------------------------------------------------------------------- |
| `preprocessing/` | Chia tập, kiểm tra ảnh và nhãn                                                         |
| `splits/`        | Danh sách ảnh train, val, test                                                         |
| `pipeline/`      | Code ba mô hình và chương trình chấm điểm dùng chung ([cách chấm](pipeline/README.md)) |
| `ket_qua/`       | Tham số, ngưỡng đã chọn và kết quả test                                                |

## Nguồn dữ liệu

K. Boniche và cộng sự, "PIO, A Large-Scale Dataset for Broiler Chicken Detection under Real Poultry Farming Conditions", Scientific Data, 2026. Giấy phép CC BY 4.0.
