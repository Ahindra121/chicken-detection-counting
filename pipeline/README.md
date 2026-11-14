# Quy ước chung cho ba mô hình (bài 1: chỉ PIO)

Mỗi thành viên **tự viết code** cho mô hình của mình (M1 HOG + SVM, M2 Faster R-CNN, M3 YOLOv8n). Phần chung chỉ gồm dữ liệu, cách chia **train/test** và **cách chấm điểm**, để ba mô hình được so sánh công bằng.

Mọi lệnh chạy từ thư mục gốc `CV_chicken`. Trước khi bắt đầu phải làm xong phần cài đặt và lấy dữ liệu trong `README.md` ở thư mục gốc (`kiem_tra` ra `KHONG CO LOI`).

## Phần chung (không ai tự sửa)

| File | Nội dung |
| --- | --- |
| `splits/pio_train.txt` | **Tập train chung**: 1.256 ảnh, 277.024 con |
| `splits/pio_test.txt` | **Tập test chung**: 231 ảnh, 50.259 con. Chỉ chạy một lần ở cuối |
| `pipeline/cau_hinh.py` | Đọc danh sách, đọc nhãn, lưu file dự đoán, đọc/ghi `tham_so.json` |
| `pipeline/danh_gia.py` | Kiểm tra file dự đoán, chọn ngưỡng, tính P/R/mAP/MAE/MAPE, theo nhóm (E4), vùng trống (E5), bảng tổng hợp |

Cần sửa phần chung thì báo cả nhóm, sửa một lần cho cả ba.

## Việc của mỗi người

Viết code của mình trong `pipeline/`, đặt tên bắt đầu bằng mã mô hình, ví dụ `pipeline/m2_frcnn.py`. Cách viết, thư viện, tham số, cách chia val là tùy mỗi người, miễn tuân theo các quy tắc dưới đây.

### Quy tắc dữ liệu

- Chỉ train và chọn tham số trên ảnh của `pio_train` (`C.doc_ds('pio_train')`). **Không dùng ảnh test** cho bất cứ việc gì trước bước test cuối: không train, không chọn tham số, không xem thử.
- **Ai cần val thì tự tách từ `pio_train`** (ví dụ để chọn số epoch, chọn `C` của SVM, chọn ngưỡng). Lưu danh sách val của mình vào một file, ví dụ `ket_qua/du_lieu/m2_val.txt` bằng `C.ghi_ds(...)`, và ghi rõ cách tách trong báo cáo.
  - **Lưu ý khi tự tách:** PIO có nhiều ảnh trùng hoặc gần trùng (hai khung hình liên tiếp của cùng camera). Tách ngẫu nhiên từng ảnh thì ảnh gần trùng sẽ nằm ở cả phần train lẫn val, kết quả trên val đẹp hơn thực tế và ngưỡng chọn ra bị lệch.
  - **Có sẵn một cách tách gợi ý, không bắt buộc:** `splits/goi_y_train_con.txt` (1.066 ảnh) + `splits/goi_y_val.txt` (190 ảnh). Cách tách này gom ảnh gần giống nhau thành nhóm trước khi chia, phân đều theo chuồng–tuần, nên không lọt ảnh trùng vào val.
- Mô hình cuối cùng (dùng để test) có thể train trên toàn bộ `pio_train` hoặc trên phần còn lại sau khi tách val, tùy mỗi người; ghi rõ trong báo cáo.
- Nhãn: `C.doc_gt(anh)` trả về khung thật dạng pixel `[x1, y1, x2, y2]`. Nếu thư viện tự đọc file nhãn YOLO (ví dụ ultralytics), gọi `C.kiem_tra_da_don(danh_sach)` trước khi train để chắc nhãn đã dọn.

### Định dạng file dự đoán (bắt buộc)

`danh_gia.py` chỉ chấm file đúng định dạng này. Cách dễ nhất là dùng `C.luu_du_doan` và `C.ten_du_doan`:

```python
import cau_hinh as C

ds = C.doc_ds('pio_test')                # hoac file val cua ban, vd 'ket_qua/du_lieu/m2_val.txt'
dh = C.DongHo()
kq = {}
for anh in ds:
    boxes, scores = <mo hinh cua ban du doan tren anh C.tuyet_doi(anh)>
    kq[anh] = (boxes, scores)            # boxes: mang N x 4, scores: mang N
t = dh() / len(ds)                       # giay moi anh
C.luu_du_doan(C.ten_du_doan('m2', 'chinh', 'pio_test'), kq, mo_hinh='m2', ds='pio_test', giay_moi_anh=t)
# -> ket_qua/du_doan/m2_chinh_pio_test.json
```

| Yêu cầu | Lý do |
| --- | --- |
| Khóa của `kq` là **đúng chuỗi** trong file danh sách, và **đủ mọi ảnh** (ảnh không có khung nào thì để mảng rỗng) | Thiếu ảnh thì MAE bị tính sai; `danh_gia.py` sẽ từ chối |
| `boxes` là pixel trên **ảnh gốc** (1920×1080), dạng `[x1, y1, x2, y2]` | Nếu mô hình chạy trên ảnh thu nhỏ thì phải đổi lại về ảnh gốc |
| `scores`: càng lớn càng chắc là gà; thang nào cũng được (độ tin cậy 0–1, điểm SVM âm/dương đều được) | Ngưỡng được chọn sau |
| Lưu **mọi khung từ điểm rất thấp trở lên** (ví dụ độ tin cậy ≥ 0,01), không tự lọc theo ngưỡng | `chon_nguong` cần thấy cả khung điểm thấp |
| Cho phép **ít nhất 1.500 khung mỗi ảnh** | Ảnh test có tới 1.151 con. Mặc định của thư viện thường là 100 hoặc 300 và sẽ chặn số gà |
| `meta` có `mo_hinh`, `ds`, `giay_moi_anh`; `ds` là tên hoặc đường dẫn file danh sách đã dùng | Dùng cho kiểm tra và cột tốc độ |
| Tên file: `{mo_hinh}_chinh_{ds}.json` cho mô hình chính | `tong_hop` tìm file theo tên này |

Kiểm tra file trước khi chấm:

```bash
python pipeline/danh_gia.py kiem_tra --du_doan ket_qua/du_doan/m2_chinh_pio_test.json   # phai in: KIEM TRA: DAT
```

### Quy trình chấm (giống hệt cho cả ba)

```bash
# 1. Chon nguong tren val cua ban (val phai tach tu pio_train; lenh tu choi neu co anh test)
python pipeline/danh_gia.py chon_nguong --du_doan ket_qua/du_doan/m2_chinh_m2_val.json --mo_hinh m2

# 2. Du doan tren pio_test MOT LAN voi mo hinh cuoi cung, roi cham
python pipeline/danh_gia.py do         --du_doan ket_qua/du_doan/m2_chinh_pio_test.json --mo_hinh m2 --nhom   # E1 + E4
python pipeline/danh_gia.py vung_trong --du_doan ket_qua/du_doan/m2_chinh_pio_test.json --mo_hinh m2          # E5

# 3. Khi ca ba da xong
python pipeline/danh_gia.py tong_hop
```

- **Ngưỡng đếm** (khung nào được tính là gà) chỉ chọn bằng `chon_nguong` trên val của mình, lấy ngưỡng có MAE nhỏ nhất, ghi vào `tham_so.json` (mục `m1`, `m2`, `m3`). Không chọn ngưỡng trên test.
- Không quay lại chỉnh gì sau khi đã xem kết quả test.
- **Đo tốc độ trên cùng một máy:** bước dự đoán test của cả ba nên chạy trên một máy (code của cả ba đã có trong repo, chỉ cần gửi trọng số qua Drive), để cột giây/ảnh so được với nhau.

### Ghi tham số và commit

- Ghi tham số đã chọn vào `tham_so.json` bằng `C.ghi_tham_so('m2_train', epoch=..., trong_so=..., val='ket_qua/du_lieu/m2_val.txt', ...)`. Mỗi người chỉ ghi mục của mình (bắt đầu bằng `m1`, `m2` hoặc `m3`). Luôn `git pull` trước khi commit; xung đột thì giữ mục của cả ba người.
- Commit: code của mình, `ket_qua/tham_so.json`, `ket_qua/bao_cao/`. Danh sách val tự tách nằm trong `ket_qua/du_lieu/` không lên GitHub; nếu muốn lưu lại thì chép sang `splits/` với tên riêng (ví dụ `splits/m2_val.txt`) rồi commit.
- Không commit trọng số và file dự đoán (đã chặn trong `.gitignore`), gửi qua Google Drive.
- Train lâu thì chạy qua đêm và ghi log, ví dụ `> ket_qua/m2_train.log 2>&1`. Máy chỉ chạy **một việc nặng mỗi lúc**.

## Lưu ý kỹ thuật (rút ra từ lần chạy thử, RTX 4050 6 GB)

| Mô hình | Lưu ý |
| --- | --- |
| Chung | Ảnh PIO 1920×1080, gà cạnh dài 28–133 px (trung vị 57). Ảnh đông tới ~1.000 con |
| M1 · HOG + SVM | Chạy CPU, chậm nhất: phát hiện khoảng 3–10 giây/ảnh khi chạy 6 tiến trình song song. Phát hiện trên 190 ảnh val mất 10–30 phút cho mỗi giá trị tham số thử. Nên bắt đầu sớm |
| M2 · Faster R-CNN | Phải đặt `box_detections_per_img` ≥ 1500 (mặc định 100). Cạnh ngắn 540 chạy được trên card 6 GB, 800 thì không. Với ảnh ~1.000 con, bước ghép khung thật với anchor trong RPN tốn 3–4 GB VRAM và có thể làm card 6 GB lỗi `CUDA error: out of memory` giữa chừng; cách khắc phục đã thử: tính IoU theo từng nhóm khung (thay `model.rpn.box_similarity`). Mỗi epoch trên ~1.100–1.250 ảnh khoảng 3,5–4 phút |
| M3 · YOLOv8n | Phải đặt `max_det` ≥ 1500 (mặc định 300). Ultralytics tự đọc file nhãn, nên gọi `C.kiem_tra_da_don` trước khi train. Ảnh 960, batch 6: khoảng 1 phút mỗi epoch |

## Thí nghiệm phụ

- **E2 – chéo chuồng:** train trên `splits/e2_train.txt` (385 ảnh chuồng P trong `pio_train`), test trên `splits/e2_test.txt` (toàn bộ 1.005 ảnh chuồng C). Cần val thì tự tách từ `e2_train`. Đặt `mo_hinh` riêng, ví dụ `m3_e2`, để ngưỡng không ghi đè lên mô hình chính. Lưu ý `chon_nguong` chỉ nhận val nằm trong `pio_train`, nên val của E2 tách từ `e2_train` là hợp lệ.
- **E6 – bỏ từng kỹ thuật (M3):** ví dụ không tăng cường màu, hoặc có CLAHE. Mỗi biến thể đặt tên riêng và chọn ngưỡng trên val của chính nó.

## Demo

Làm sau khi có kết quả, dùng mô hình tốt nhất. Ngưỡng kiểm tra ảnh quá tối/quá mờ đã tính sẵn trên ảnh `pio_train`, nằm trong `tham_so.json` mục `anh` (độ sáng trung bình < `toi` hoặc phương sai Laplacian < `mo` thì báo lỗi, ảnh resize về rộng 960 trước khi tính).
