# Bài 1 – Phát hiện và đếm gà, chỉ dùng PIO

Train, chọn tham số và test đều trên bộ PIO (gà thịt lông trắng, camera trần chuồng nuôi). Không dùng Chicks4FreeID và ảnh nền COCO. Bài 2 (pipeline đầy đủ) dùng **đúng cách chia PIO này**, nên kết quả hai bài so được với nhau.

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

Mọi lệnh sau đều chạy khi đã `activate` môi trường này. `pandas` và `scikit-learn` được giữ ở bản cũ vì Windows trên máy nhóm chặn DLL của bản mới (lỗi `An Application Control policy has blocked this file`). Gặp lỗi này với gói khác thì thử bản cũ hơn của gói đó và báo cả nhóm để cùng sửa `requirements.txt`.

## Cấu trúc

| Thư mục / file | Nội dung |
| --- | --- |
| `Datasets/PIO/` | Bộ PIO: 1.487 ảnh (`images/train` 1.035, `images/val` 452) và nhãn YOLO đã dọn. **Không đưa lên GitHub**, lấy từ Google Drive của nhóm (mục "Lấy dữ liệu") |
| `splits/split_2buoc.json` | Kết quả chia tập (đã khóa). Các file danh sách `.txt` được tạo từ file này |
| `splits/pio_rows.json`, `pio_md5.txt`, `val_leak.json` | Thống kê từng ảnh, MD5 từng ảnh, danh sách ảnh val gốc trùng train gốc |
| `splits/e5_vung_trong.json` | 103 vùng 320×320 không có gà trên ảnh test, dùng cho E5 |
| `preprocessing/tien_xu_ly.py` | Kiểm tra MD5, dọn nhãn, tạo danh sách, kiểm tra |
| `preprocessing/original_scripts/` | Script đã dùng để thống kê và chia tập lúc chạy thử, để tham khảo |
| `preprocessing/backup_original_labels/` | Tạo ra khi chạy `don_nhan`: bản gốc các file nhãn bị sửa hoặc xóa |
| `pipeline/` | Phần chung: `cau_hinh.py` (đọc dữ liệu, lưu dự đoán), `danh_gia.py` (chấm điểm). Mỗi thành viên tự thêm code mô hình của mình vào đây theo quy ước trong [pipeline/README.md](pipeline/README.md) |
| `ket_qua/` | Tạo ra khi chạy pipeline: `tham_so.json`, `bao_cao/` (lên GitHub); trọng số, dự đoán (không lên GitHub) |

Thư mục `train/val` trong `Datasets/PIO/images` là cách chia của tác giả, **không dùng**. Cách chia của đồ án nằm trong `splits/`.

## Lấy dữ liệu

Dữ liệu được dọn **một lần** bởi người làm phần chung, rồi chia sẻ qua Google Drive. Cả nhóm dùng đúng bản đã dọn này.

**Thành viên:**

1. Tải `PIO_clean.zip` từ Google Drive của nhóm (link được gửi riêng, không ghi trong repo).
2. Giải nén vào thư mục gốc repo sao cho có đúng `Datasets/PIO/images/{train,val}` và `Datasets/PIO/labels/{train,val}`.
3. Chạy kiểm tra:

```bash
python preprocessing/tien_xu_ly.py kiem_tra_md5   # phai in: GIONG BAN NHOM DA DUNG
python preprocessing/tien_xu_ly.py kiem_tra       # phai in: KHONG CO LOI
```

Không cần chạy `don_nhan` và `danh_sach`: nhãn trên Drive đã dọn, danh sách `splits/*.txt` đã có trong repo. `kiem_tra` ra `XEM LAI` thì có thể đã lấy nhầm bản chưa dọn hoặc giải nén sai chỗ; báo người làm phần chung.

**Người làm phần chung (làm một lần):**

1. Tải bộ PIO gốc tại https://doi.org/10.5281/zenodo.16686320 (không cần `Videos 2023.rar` và `0002.mp4`), giải nén vào `Datasets/PIO` như trên.
2. Chạy lần lượt:

```bash
python preprocessing/tien_xu_ly.py kiem_tra_md5   # phai in: GIONG BAN NHOM DA DUNG
python preprocessing/tien_xu_ly.py don_nhan       # lan dau: Sua 5 file nhan, bo 5 khung kich thuoc 0
python preprocessing/tien_xu_ly.py danh_sach      # tao splits/*.txt
python preprocessing/tien_xu_ly.py kiem_tra       # phai in: KHONG CO LOI
```

3. Nén thư mục `Datasets` thành `PIO_clean.zip` (bên trong là `Datasets/PIO/...`), tải lên Google Drive và gửi link riêng cho thành viên.
4. Commit `splits/*.txt` và `preprocessing/backup_original_labels/` lên GitHub.

Nếu `kiem_tra_md5` ra `KHAC BAN CU` thì tác giả đã đổi dữ liệu, cách chia hiện tại không dùng được nữa. Báo cả nhóm trước khi làm tiếp, **không tự chia lại**.

Dự phòng khi không lấy được từ Drive: thành viên làm theo đúng các bước của người làm phần chung (tải từ Zenodo, chạy đủ 4 lệnh). Kết quả giống hệt bản trên Drive.

## Các bước tiền xử lý

| Bước | Cách làm | Kết quả |
| --- | --- | --- |
| 1. Dọn nhãn (`don_nhan`) | Xóa `labels/train/classes.txt` (file thừa) và hai file `.cache` cũ (lưu đường dẫn trên máy tác giả); bỏ 5 khung có chiều rộng 0 (lỗi gán nhãn); viết lại `dataset.yaml` (đường dẫn gốc là `/app/data` của tác giả). Ảnh không bị sửa | 327.288 → 327.283 khung |
| 2. Thống kê từng ảnh | `original_scripts/pio_audit.py`: kích thước ảnh, số con, chuồng, tuần | `pio_rows.json` |
| 3. Tìm ảnh trùng | MD5 từng ảnh; `original_scripts/pio_dups.py` | 122 nhóm ảnh trùng hệt; 59/452 ảnh `val` gốc trùng ảnh `train` gốc, nên không dùng cách chia có sẵn |
| 4. Chia train/test theo nhóm ảnh | `original_scripts/make_split_2buoc.py`: gom ảnh trùng MD5 hoặc tương quan ảnh xám 64×36 trên 0,85 thành nhóm (1.015 nhóm), cả nhóm luôn vào cùng một tập. Tách 15% làm test (seed 0), phân tầng theo chuồng–tuần. Ảnh `K` chỉ vào train. Sau đó tách tiếp 15% của train làm val chung (seed 1), cùng cách gom nhóm và phân tầng | `split_2buoc.json` (cột `buoc1`: train/test; cột `buoc2`: train/val/test). Tương quan lớn nhất test–train 0,850 |
| 5. Tạo danh sách (`danh_sach`) | Đọc `split_2buoc.json` | Các file `splits/*.txt` |

Bước 2–4 đã làm xong, kết quả nằm trong `splits/`. Không chạy lại bước 4, vì chia lại thì test thay đổi và kết quả không so được với bài 2. Các script trong `original_scripts/` nhận đường dẫn qua tham số dòng lệnh, xem dòng đầu mỗi file.

## Các tập (tạo bằng `danh_sach`)

Ban đầu dữ liệu chỉ chia **train/test** (85/15), và val được tách từ bên trong phần train. Như vậy mô hình nào không cần val vẫn học được toàn bộ phần train. Cả ba mô hình đều cần val (M1 chọn `C`, M2 và M3 chọn số epoch, cả ba chọn ngưỡng đếm), nên **cả nhóm dùng chung một val** là `goi_y_val`. Ba mô hình cùng train, cùng val, cùng test thì kết quả mới so được với nhau. Không ai tự tách val khác.

| File | Dùng để | Số ảnh | Số con | Tỉ lệ trên toàn bộ |
| --- | --- | --- | --- | --- |
| `goi_y_train_con.txt` | **Train** chung của cả ba mô hình | 1.066 | 237.030 | 71,7% |
| `goi_y_val.txt` | **Val** chung: chọn `C`, số epoch, ngưỡng đếm | 190 | 39.994 | 12,8% |
| `pio_test.txt` | **Test**, **chỉ chạy một lần** | 231 | 50.259 | 15,5% |
| `pio_train.txt` | Toàn bộ phần train (= train + val). Không dùng để train; chỉ để kiểm tra val nằm trong phần train và tính ngưỡng ảnh tối/mờ | 1.256 | 277.024 | 84,5% |
| `e2_train.txt` | E2: train trên chuồng P (phần nằm trong `pio_train`). Val của E2 tách từ đây, không dùng `goi_y_val` vì có ảnh chuồng C | 385 | 23.331 | |
| `e2_test.txt` | E2: test trên toàn bộ chuồng C | 1.005 | 292.888 | |

Tên file vẫn có chữ `goi_y` (gợi ý) vì cách chia đã khóa. Đổi tên thì phải sửa cả phần chung.

Số con mỗi ảnh: train từ 1 đến 981 (trung vị 183), test từ 27 đến 1.151 (trung vị 155). Khi dự đoán phải cho phép ít nhất 1.500 khung mỗi ảnh.

Số ảnh theo chuồng và tuần (train / test):

| Tuần | Chuồng C | Chuồng P |
| --- | --- | --- |
| 1 | 135 / 24 | 110 / 20 |
| 2 | 218 / 43 | 32 / 14 |
| 3 | 157 / 27 | 57 / 10 |
| 4 | 147 / 26 | 123 / 22 |
| 5 | 14 / 3 | 32 / 6 |
| 6 | 181 / 30 | 31 / 6 |
| `K` | 19 / 0 | |

## Lưu ý

- Bài 1 không có gà màu và không có ảnh nền khi train. Kết quả trên ảnh lạ (E5) sẽ kém; ghi đúng số đo được và nêu ở phần Hạn chế.
- `pio_test` nằm trong test của bài 2. Xem kết quả test bài 1 xong thì **không chỉnh tham số bài 2 theo kết quả đó**.
- Bài 1 bỏ E3 (chéo bộ dữ liệu) và các biến thể E6 liên quan đến Chicks4FreeID, COCO; không đo báo nhầm trên ảnh COCO và vịt.
