# Định dạng file dự đoán và cách chấm

Ba mô hình M1, M2, M3 lưu dự đoán theo cùng một định dạng để chấm bằng cùng một chương trình `danh_gia.py`. Mọi lệnh chạy từ thư mục gốc của repo.

## Quy tắc chung

- Train trên `train`, chọn tham số và ngưỡng trên `val`, đánh giá trên `test` ở bước cuối. Không dùng ảnh test để train hay chọn tham số.
- Ba mô hình dùng chung một cách chia trong `splits/`.
- Không sửa file nào trong `Datasets/PIO`. Ultralytics tự ghi file tạm cạnh nhãn, nên M3 chép dữ liệu sang `ket_qua/du_lieu/m3_yolo/` rồi train trên bản chép.
- Mọi bước dùng seed 0.

## File dự đoán

Lưu bằng `C.luu_du_doan`, tên file là `ket_qua/du_doan/{mo_hinh}_{nhan}_{ds}.json`:

```python
import cau_hinh as C

kq = {}
for anh in C.doc_ds('val'):
    boxes, scores = ...                  # du doan tren anh C.tuyet_doi(anh)
    kq[anh] = (boxes, scores)            # boxes: mang N x 4, scores: mang N
C.luu_du_doan(C.ten_du_doan('m2', 'chinh', 'val'), kq, mo_hinh='m2', ds='val')
```

| Yêu cầu | Lý do |
| --- | --- |
| Có đủ mọi ảnh trong danh sách, ảnh không có hộp nào thì để mảng rỗng | Thiếu ảnh thì MAE bị tính sai |
| Hộp dạng `[x1, y1, x2, y2]`, tính bằng pixel trên ảnh gốc | Nhãn thật cũng tính trên ảnh gốc |
| Điểm càng lớn càng chắc là gà, thang nào cũng được | Mỗi mô hình có ngưỡng riêng |
| Lưu mọi hộp từ điểm rất thấp, không lọc trước | Bước chọn ngưỡng cần cả hộp điểm thấp |
| Cho phép ít nhất 1500 hộp mỗi ảnh | Ảnh đông nhất có 1151 con, mặc định của thư viện chỉ 100 hoặc 300 |

## Các lệnh của `danh_gia.py`

| Lệnh | Việc |
| --- | --- |
| `kiem_tra --du_doan <file>` | Kiểm tra file đúng định dạng và đủ ảnh |
| `chon_nguong --du_doan <file val> --mo_hinh m2` | Chọn ngưỡng có MAE nhỏ nhất trên val, ghi vào `ket_qua/tham_so.json`. Tự từ chối nếu file có ảnh ngoài val |
| `do --du_doan <file test> --mo_hinh m2 --nhom` | Tính MAE, MAPE, độ lệch, Precision, Recall, mAP; `--nhom` chia thêm theo mật độ, chuồng, tuần tuổi |
| `tong_hop` | In bảng so sánh ba mô hình từ `ket_qua/bao_cao/` |
