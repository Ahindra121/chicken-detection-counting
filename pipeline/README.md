# Quy ước chung cho ba mô hình (đếm gà trên PIO)

Bài toán: đếm số gà trong ảnh PIO bằng cách phát hiện từng con; chỉ số chính là MAE số gà trên test. Mỗi thành viên **tự viết code** cho mô hình của mình (M1 HOG + SVM, M2 Faster R-CNN, M3 YOLOv8n). Phần chung gồm dữ liệu, cách chia **train/val/test** và **cách chấm điểm**, để ba mô hình được so sánh công bằng.

Mọi lệnh chạy từ thư mục gốc `CV_chicken`. Trước khi bắt đầu phải làm xong phần cài đặt và lấy dữ liệu trong `README.md` ở thư mục gốc (`kiem_tra` ra `KHONG CO LOI`).

## Phần chung (không ai tự sửa)

| File | Nội dung |
| --- | --- |
| `splits/train.txt` | **Tập train chung** của cả ba mô hình: 1.076 ảnh, 232.642 con |
| `splits/val.txt` | **Tập val chung** của cả ba mô hình: 208 ảnh, 47.063 con |
| `splits/test.txt` | **Tập test chung**: 203 ảnh, 47.578 con. Chỉ chạy một lần ở cuối |
| `pipeline/cau_hinh.py` | Đọc danh sách, đọc nhãn, lưu file dự đoán, đọc/ghi `tham_so.json` |
| `pipeline/danh_gia.py` | Kiểm tra file dự đoán, chọn ngưỡng, tính P/R/mAP/MAE/MAPE, theo nhóm (E2), bảng tổng hợp |

Cần sửa phần chung thì báo cả nhóm, sửa một lần cho cả ba.

## Việc của mỗi người

Viết code của mình trong `pipeline/`, đặt tên bắt đầu bằng mã mô hình, ví dụ `pipeline/m2_frcnn.py`. Cách viết, thư viện, tham số là tùy mỗi người, miễn tuân theo các quy tắc dưới đây.

### Quy tắc dữ liệu

- **Cả ba mô hình dùng chung một cách chia train/val/test** (tạo bằng `preprocessing/chia_tap.py`, đã khóa):

| Việc | Tập | Lệnh đọc |
| --- | --- | --- |
| Train | `train` (1.076 ảnh) | `C.doc_ds('train')` |
| Chọn tham số và ngưỡng | `val` (208 ảnh) | `C.doc_ds('val')` |
| Test, chỉ một lần | `test` (203 ảnh) | `C.doc_ds('test')` |

- Tỉ lệ train/val/test khoảng 72/14/14. Ảnh được chia theo nhóm ảnh gần giống, phân đều theo chuồng–tuần, nên không có ảnh gần trùng nằm ở hai tập. Không ai tự tách val khác: val khác nhau thì kết quả ba mô hình không so được với nhau.
- **Không dùng ảnh test** cho bất cứ việc gì trước bước test cuối: không train, không chọn tham số, không xem thử.
- Mô hình cuối cùng (dùng để test) là mô hình đã train trên `train` với tham số tốt nhất trên `val` (M2, M3: trọng số của epoch tốt nhất). Không train lại, cả ba mô hình làm giống nhau.
- **Không sửa file nào trong `Datasets/PIO`** (bản gốc của tác giả). Nhãn: `C.doc_gt(anh)` trả về khung thật dạng pixel `[x1, y1, x2, y2]`. Nếu thư viện tự đọc file nhãn YOLO và ghi file vào thư mục dữ liệu (ví dụ ultralytics ghi `.cache`), thì chép dữ liệu sang `ket_qua/du_lieu/` rồi train trên bản chép, như M3 đang làm.

### Định dạng file dự đoán (bắt buộc)

`danh_gia.py` chỉ chấm file đúng định dạng này. Cách dễ nhất là dùng `C.luu_du_doan` và `C.ten_du_doan`:

```python
import cau_hinh as C

ds = C.doc_ds('test')                    # hoac 'val' khi du doan tren val
kq = {}
for anh in ds:
    boxes, scores = <mo hinh cua ban du doan tren anh C.tuyet_doi(anh)>
    kq[anh] = (boxes, scores)            # boxes: mang N x 4, scores: mang N
C.luu_du_doan(C.ten_du_doan('m2', 'chinh', 'test'), kq, mo_hinh='m2', ds='test')
# -> ket_qua/du_doan/m2_chinh_test.json
```

| Yêu cầu | Lý do |
| --- | --- |
| Khóa của `kq` là **đúng chuỗi** trong file danh sách, và **đủ mọi ảnh** (ảnh không có khung nào thì để mảng rỗng) | Thiếu ảnh thì MAE bị tính sai; `danh_gia.py` sẽ từ chối |
| `boxes` là pixel trên **ảnh gốc** (1920×1080), dạng `[x1, y1, x2, y2]` | Nếu mô hình chạy trên ảnh thu nhỏ thì phải đổi lại về ảnh gốc |
| `scores`: càng lớn càng chắc là gà; thang nào cũng được (độ tin cậy 0–1, điểm SVM âm/dương đều được) | Ngưỡng được chọn sau |
| Lưu **mọi khung từ điểm rất thấp trở lên** (ví dụ độ tin cậy ≥ 0,01), không tự lọc theo ngưỡng | `chon_nguong` cần thấy cả khung điểm thấp |
| Cho phép **ít nhất 1.500 khung mỗi ảnh** | Có ảnh tới 1.151 con. Mặc định của thư viện thường là 100 hoặc 300 và sẽ chặn số gà |
| `meta` có `mo_hinh`, `ds`; `ds` là tên hoặc đường dẫn file danh sách đã dùng | Dùng để kiểm tra đủ ảnh |
| Tên file: `{mo_hinh}_chinh_{ds}.json` cho mô hình chính | `tong_hop` tìm file theo tên này |

Kiểm tra file trước khi chấm:

```bash
python pipeline/danh_gia.py kiem_tra --du_doan ket_qua/du_doan/m2_chinh_test.json   # phai in: KIEM TRA: DAT
```

### Quy trình chấm (giống hệt cho cả ba)

```bash
# 1. Chon nguong tren val chung (lenh tu choi neu file co anh ngoai val)
python pipeline/danh_gia.py chon_nguong --du_doan ket_qua/du_doan/m2_chinh_val.json --mo_hinh m2

# 2. Du doan tren test MOT LAN voi mo hinh cuoi cung, roi cham
python pipeline/danh_gia.py do --du_doan ket_qua/du_doan/m2_chinh_test.json --mo_hinh m2 --nhom   # E1 + E2

# 3. Khi ca ba da xong
python pipeline/danh_gia.py tong_hop
```

- **Ngưỡng đếm** (khung nào được tính là gà) chỉ chọn bằng `chon_nguong` trên `val`, lấy ngưỡng có MAE nhỏ nhất, ghi vào `tham_so.json` (mục `m1`, `m2`, `m3`). Không chọn ngưỡng trên test.
- Không quay lại chỉnh gì sau khi đã xem kết quả test.
- Mỗi người train và dự đoán trên máy của mình. Đồ án chỉ so sánh kết quả đếm, không so sánh tốc độ.
- Mọi bước dùng seed 0 (M1 `SEED`, M2 `random.seed` / `torch.manual_seed`, M3 `--seed`), mỗi mô hình train một lần.

### Ghi tham số và commit

- Ghi tham số đã chọn vào `tham_so.json` bằng `C.ghi_tham_so('m2_train', epoch=..., trong_so=..., val='val', ...)`. Mỗi người chỉ ghi mục của mình (bắt đầu bằng `m1`, `m2` hoặc `m3`). Luôn `git pull` trước khi commit; xung đột thì giữ mục của cả ba người.
- Commit: code của mình, `ket_qua/tham_so.json`, `ket_qua/bao_cao/`.
- Không commit trọng số, file dự đoán và `ket_qua/du_lieu/` (đã chặn trong `.gitignore`), gửi qua Google Drive nếu cần.
- Train lâu thì chạy nền và ghi log, ví dụ `> ket_qua/m2_train.log 2>&1`.

## Lưu ý kỹ thuật (rút ra từ lần chạy thử)

| Mô hình | Lưu ý |
| --- | --- |
| Chung | Ảnh PIO 1920×1080, gà cạnh dài 28–133 px (trung vị 57). Ảnh đông tới ~1.000 con |
| M1 · HOG + SVM | Chạy CPU, quét kim tự tháp ảnh nên phát hiện lâu nhất; mỗi giá trị `C` phải phát hiện lại trên toàn bộ val. Nên bắt đầu sớm |
| M2 · Faster R-CNN | Phải đặt `box_detections_per_img` ≥ 1500 (mặc định 100). Cạnh ngắn 540 chạy được trên card 6 GB, 800 thì không. Với ảnh ~1.000 con, bước ghép khung thật với anchor trong RPN tốn 3–4 GB VRAM và có thể gây `CUDA error: out of memory` giữa chừng; cách khắc phục đã thử: tính IoU theo từng nhóm khung (thay `model.rpn.box_similarity`) |
| M3 · YOLOv8n | Phải đặt `max_det` ≥ 1500 (mặc định 300). Ultralytics tự đọc file nhãn và ghi `.cache` cạnh thư mục nhãn, nên `m3_yolo.py train` chép ảnh và nhãn sang `ket_qua/du_lieu/m3_yolo/` (khoảng 1,3 GB) rồi train trên bản chép |

## Demo

Làm sau khi có kết quả (giao diện Gradio chạy cục bộ).

- **Chọn mô hình (`m1` / `m2` / `m3`):** cho phép chọn 1 trong 3 mô hình để so sánh trực tiếp trên cùng ảnh, mặc định chọn mô hình tốt nhất. Hệ thống tự kiểm tra file trọng số trong `ket_qua/trong_so/` và ngưỡng trong `tham_so.json`; mô hình nào chưa train xong (thiếu trọng số hoặc ngưỡng) sẽ bị vô hiệu hóa trên giao diện. Chỉ nạp một mô hình tại một thời điểm để tránh tràn VRAM 6 GB.
- **Ngưỡng và hiển thị:** mặc định dùng đúng `nguong` đã chọn trên val của mô hình đang chọn trong `tham_so.json` (kèm thanh trượt để thử kéo đổi ngưỡng trực tiếp). Khi vẽ lên ảnh chỉ vẽ khung mảnh và ẩn chữ độ tin cậy mặc định (tránh che khuất gà ở ảnh đông tới hàng trăm con, có tùy chọn bật khi cần); file JSON và CSV tải về vẫn ghi đầy đủ tọa độ và độ tin cậy từng khung.
- **Kiểm tra ảnh đầu vào:** ngưỡng kiểm tra ảnh quá tối/quá mờ bằng 0,8 × giá trị nhỏ nhất trên tập `train` (`python preprocessing/tien_xu_ly.py nguong_anh`), ghi vào `tham_so.json` mục `anh` (độ sáng trung bình < `toi` hoặc phương sai Laplacian < `mo` thì báo lỗi, ảnh resize về rộng 960 trước khi tính).
- **Quy ước cho code mô hình:** mỗi file trong `pipeline/` (`m1_*`, `m2_*`, `m3_*`) nên tách sẵn hàm dự đoán nhận 1 ảnh và trả về `(boxes, scores)` đúng định dạng pixel ảnh gốc để Demo gọi thống nhất.
