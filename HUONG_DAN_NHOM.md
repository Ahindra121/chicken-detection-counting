# Cập nhật đồ án: làm lại trên branch `pio_goc`

## 1. Đã thay đổi gì

- **Dataset:** dùng **PIO bản gốc** của tác giả, không sửa file nào (giảng viên yêu cầu). Code chỉ đọc dữ liệu, không ghi gì vào `Datasets/PIO`.
- **Bài toán:** đếm số gà trong ảnh chuồng. Mô hình phát hiện từng con, số gà là số khung. Chỉ số chính là **MAE số gà trên test**.
- **Chia tập mới:** `splits/train.txt` (1.076 ảnh), `val.txt` (208), `test.txt` (203).
  - Ảnh trùng hoặc gần giống nhau luôn nằm cùng một tập.
  - Mỗi tập có đủ các chuồng và tuần tuổi.
  - Cả ba mô hình dùng chung ba tập này. Không ai tự tách val riêng.
- **Thí nghiệm** chỉ còn hai: **E1** là kết quả chính trên test; **E2** là kết quả test chia theo mật độ, chuồng, tuần tuổi. Đã bỏ các thí nghiệm khác.
- **Seed 0** cho mọi bước, mỗi mô hình train một lần.
- **Không so sánh tốc độ.** Mỗi người train trên máy của mình.
- **Kết quả cũ không dùng được nữa** vì đã đổi cách chia tập. Cả ba mô hình đều phải train lại.

## 2. Ai cũng phải làm trước

```bash
git fetch
git switch pio_goc
```

Lấy dataset gốc:

- **Tải mới:** tải PIO tại https://doi.org/10.5281/zenodo.16686320, đổi tên thư mục `data` thành `PIO`, rồi đặt vào `Datasets/`.
- **Đang có bản đã dọn cũ (`PIO_clean`):** giải nén file `nhan_goc_PIO.zip` (nhóm gửi riêng) đè lên thư mục gốc repo.

Sau đó kiểm tra:

```bash
python preprocessing/tien_xu_ly.py kiem_tra_md5   # phai in: GIONG BAN NHOM DA DUNG
python preprocessing/tien_xu_ly.py kiem_tra       # phai in: KHONG CO LOI
```

Ra kết quả khác thì báo nhóm, **không tự chia lại tập**.

## 3. Quy trình cho mỗi mô hình (giống nhau cho cả ba)

1. Train trên `train`, chọn tham số trên `val`. M1 chọn `C`, còn M2 và M3 chọn số epoch.
2. Dự đoán trên `val`, rồi chọn ngưỡng đếm:

   ```bash
   python pipeline/danh_gia.py chon_nguong --du_doan ket_qua/du_doan/mX_chinh_val.json --mo_hinh mX
   ```

3. Dự đoán trên `test` **đúng một lần**, rồi chấm:

   ```bash
   python pipeline/danh_gia.py do --du_doan ket_qua/du_doan/mX_chinh_test.json --mo_hinh mX --nhom
   ```

4. Commit `ket_qua/tham_so.json` và `ket_qua/bao_cao/`. Luôn `git pull` trước khi commit; nếu bị xung đột thì giữ phần của cả ba người.

(`mX` là `m1`, `m2` hoặc `m3`.)

## 4. Việc riêng từng người

### M1 (HOG + SVM)

- Train lại bằng `pipeline/m1_hog_svm.py`:

  ```bash
  python pipeline/m1_hog_svm.py huan_luyen --C 0.01      # thu C = 0.001 / 0.01 / 0.1
  python pipeline/m1_hog_svm.py du_doan --ds val
  python pipeline/m1_hog_svm.py du_doan --ds test --danh_gia_cuoi
  ```

- Seed đã đổi từ 42 thành 0.
- Có thêm file tham khảo `pipeline/m1_tham_khao.py`, viết lại từ bản chạy thử trước đây, khác bản chính ở 3 điểm: mẫu dương cắt ô vuông, mẫu âm khó lấy từ khung phát hiện thật, HOG bật `transform_sqrt`. Muốn so với bản chính thì **chỉ so trên `val`**, không so trên test.

### M2 (Faster R-CNN)

- Code chỉ đổi tên tập, cách train giữ nguyên.

  ```bash
  python pipeline/m2_frcnn.py train
  python pipeline/m2_frcnn.py du_doan --ds val
  python pipeline/m2_frcnn.py du_doan --ds test
  ```

### M3 (YOLOv8n)

- Cách train giữ nguyên.
- `m3_yolo.py` đã bỏ các biến thể cũ và thêm bước tự chép ảnh và nhãn sang `ket_qua/du_lieu/m3_yolo/` (khoảng 1,3 GB) trước khi train. Lý do: ultralytics ghi file `.cache` vào thư mục dữ liệu, mà dataset gốc không được sửa. Nhớ xem lại phần này.
- Chạy trên Colab: upload `PIO_goc.zip` lên Drive.

  ```bash
  python pipeline/m3_yolo.py train
  python pipeline/m3_yolo.py du_doan --ds val
  python pipeline/m3_yolo.py du_doan --ds test
  ```

## 5. Lưu ý

- **Không dùng ảnh test** trước bước test cuối: không train, không chọn tham số, không xem thử.
- Không sửa `Datasets/PIO`, không chạy lại `chia_tap.py`.
- Muốn sửa file dùng chung (`cau_hinh.py`, `danh_gia.py`, `splits/`) thì báo nhóm trước.
- Không commit dataset, trọng số, file dự đoán. Gửi qua Drive nếu cần.
- Chi tiết xem `README.md`, `pipeline/README.md` và `Pipeline.md` trên branch `pio_goc`.
