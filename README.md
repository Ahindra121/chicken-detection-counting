# Đếm gà trong chuồng trên bộ PIO

**Bài toán:** cho một ảnh chụp từ camera trần chuồng gà, đếm số con gà trong ảnh. Mô hình phát hiện từng con (bounding box), số gà = số khung. So sánh ba mô hình M1 HOG + SVM, M2 Faster R-CNN, M3 YOLOv8n; chỉ số chính là **MAE số gà** trên tập test.

Đồ án chỉ dùng bộ PIO (gà thịt lông trắng, camera trần chuồng nuôi), giữ nguyên bản gốc của tác giả, không sửa file nào.

Mọi lệnh chạy từ thư mục gốc `CV_chicken`. Mỗi dòng trong file danh sách là đường dẫn ảnh tính từ thư mục gốc. Nhãn nằm ở cùng chỗ, thay `/images/` bằng `/labels/` và đuôi `.jpg` bằng `.txt`.

Thứ tự cho thành viên mới: **cài môi trường → lấy dữ liệu → chạy phần mô hình của mình** theo [pipeline/README.md](pipeline/README.md). Tài liệu thiết kế: [Pipeline.md](Pipeline.md).

## Cài môi trường

Python 3.11. Người làm M2, M3 cần card NVIDIA.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available())"     # M2, M3: phai in True
```

Mọi lệnh sau đều chạy khi đã `activate` môi trường này. `pandas` và `scikit-learn` được giữ ở bản cũ vì có máy Windows chặn DLL của bản mới (lỗi `An Application Control policy has blocked this file`). Gặp lỗi này với gói khác thì thử bản cũ hơn của gói đó và báo cả nhóm để cùng sửa `requirements.txt`.

## Cấu trúc

| Thư mục / file | Nội dung |
| --- | --- |
| `Datasets/PIO/` | Bộ PIO **bản gốc** của tác giả: 1.487 ảnh (`images/train` 1.035, `images/val` 452), nhãn YOLO. **Không sửa, không đưa lên GitHub**, lấy theo mục "Lấy dữ liệu" |
| `splits/train.txt`, `val.txt`, `test.txt` | Cách chia train/val/test của nhóm (đã khóa) |
| `splits/pio_md5.txt` | MD5 từng ảnh, để kiểm tra mọi người dùng cùng một bộ ảnh |
| `splits/chia_tap.json` | Tham số đã dùng khi chia và từng ảnh: chuồng, tuần, số con, nhóm, tập |
| `preprocessing/chia_tap.py` | Chia tập (chạy một lần, đã chạy xong) |
| `preprocessing/tien_xu_ly.py` | Kiểm tra MD5, kiểm tra ảnh, nhãn và các tập; tính ngưỡng ảnh cho demo |
| `pipeline/` | Phần chung: `cau_hinh.py` (đọc dữ liệu, lưu dự đoán), `danh_gia.py` (chấm điểm), và code ba mô hình. Quy ước trong [pipeline/README.md](pipeline/README.md) |
| `demo.py` | Giao diện Gradio: chọn mô hình, đưa ảnh vào, nhận số gà và ảnh có khung |
| `ket_qua/` | Tạo ra khi chạy: `tham_so.json`, `bao_cao/` (lên GitHub); trọng số, dự đoán, dữ liệu tạm (không lên GitHub) |

Thư mục `train/val` trong `Datasets/PIO/images` là cách chia của tác giả, **không dùng**: 59/452 ảnh `val` gốc trùng hệt ảnh `train` gốc. Cách chia của đồ án nằm trong `splits/`.

## Lấy dữ liệu

1. Tải bộ PIO gốc tại https://doi.org/10.5281/zenodo.16686320 (không cần `Videos 2023.rar` và `0002.mp4`), hoặc lấy file nhóm đã gửi qua Google Drive.
2. Giải nén sao cho có đúng `Datasets/PIO/images/{train,val}` và `Datasets/PIO/labels/{train,val}`. Trong file nén của tác giả, dữ liệu nằm trong thư mục `data/`: đổi tên `data` thành `PIO` rồi đặt vào `Datasets/`.
3. Chạy kiểm tra:

```bash
python preprocessing/tien_xu_ly.py kiem_tra_md5   # phai in: GIONG BAN NHOM DA DUNG
python preprocessing/tien_xu_ly.py kiem_tra       # phai in: KHONG CO LOI
```

Không cần chạy `chia_tap.py`: các file `splits/*` đã có trong repo. `kiem_tra_md5` ra `KHAC BAN CU` thì ảnh trên máy khác bản nhóm đã dùng (tải lỗi, lấy nhầm bản, hoặc tác giả đổi dữ liệu); báo cả nhóm, **không tự chia lại**.

## Cách chia train/val/test

`preprocessing/chia_tap.py` (seed 0) chia một lần ra ba tập, tỉ lệ mục tiêu 70/15/15:

| Bước | Cách làm |
| --- | --- |
| 1. Gom nhóm ảnh | Hai ảnh cùng nhóm nếu trùng MD5 hoặc tương quan ảnh xám 64×36 trên 0,85 (gom bắc cầu). Được 1.015 nhóm, nhóm lớn nhất 101 ảnh. Cả nhóm luôn vào cùng một tập, để ảnh gần trùng không nằm ở cả train và test |
| 2. Phân tầng | Theo chuồng–tuần (C-W1 ... P-W6). 19 ảnh `K` không có tuần nên vào hết train |
| 3. Chia | Trong mỗi tầng, xáo các nhóm, xếp nhóm lớn trước, lần lượt đưa vào tập đang thiếu nhiều nhất so với 70/15/15 (tính theo số ảnh) |
| 4. Kiểm tra | Không nhóm nào bị tách. Tương quan lớn nhất giữa hai tập: test–train 0,847, val–train 0,848, test–val 0,848 (đều dưới 0,85) |

Không chạy lại `chia_tap.py`: chia lại thì test thay đổi, kết quả cũ không so được nữa.

## Các tập

| File | Dùng để | Số ảnh | Tỉ lệ | Số con | Con/ảnh (ít nhất / trung vị / nhiều nhất) | Ảnh trên 300 con |
| --- | --- | --- | --- | --- | --- | --- |
| `train.txt` | Train chung của cả ba mô hình | 1.076 | 72,4% | 232.642 | 1 / 177 / 1.151 | 275 |
| `val.txt` | Val chung: chọn `C`, số epoch, ngưỡng đếm | 208 | 14,0% | 47.063 | 3 / 179 / 941 | 55 |
| `test.txt` | Test, **chỉ chạy một lần** | 203 | 13,7% | 47.578 | 2 / 192 / 923 | 61 |

Train hơi quá 70% vì ảnh `K` vào hết train và có nhóm ảnh gần giống rất lớn không chia nhỏ được. Khi dự đoán phải cho phép ít nhất 1.500 khung mỗi ảnh.

Số ảnh theo chuồng và tuần (train / val / test):

| Tuần | Chuồng C | Chuồng P |
| --- | --- | --- |
| 1 | 114 / 23 / 22 | 91 / 20 / 19 |
| 2 | 203 / 29 / 29 | 32 / 7 / 7 |
| 3 | 131 / 27 / 26 | 47 / 10 / 10 |
| 4 | 121 / 26 / 26 | 101 / 22 / 22 |
| 5 | 12 / 3 / 2 | 28 / 5 / 5 |
| 6 | 152 / 30 / 29 | 25 / 6 / 6 |
| `K` | 19 / 0 / 0 | |

## Thí nghiệm

| Thí nghiệm | Nội dung |
| --- | --- |
| **E1 – Kết quả chính** | Train trên `train`, chọn tham số và ngưỡng trên `val`, test một lần trên `test` |
| **E2 – Theo nhóm** | Chia kết quả test của E1 theo mật độ (≤ 100, 101–300, trên 300 con), chuồng, tuần tuổi |

Mọi bước dùng seed 0, mỗi mô hình train một lần. Mỗi người train trên máy của mình; đồ án chỉ so sánh kết quả đếm, không so sánh tốc độ.
