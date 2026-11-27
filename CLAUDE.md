# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Đồ án này là gì

Đồ án môn Thị giác máy tính (nhóm 3 sinh viên): **đếm số gà trong ảnh chuồng nuôi, chỉ dùng bộ PIO** (gà thịt lông trắng, camera trần). Đếm bằng cách phát hiện từng con (số gà = số khung); chỉ số chính là MAE số gà trên test. So sánh ba mô hình: M1 HOG + SVM, M2 Faster R-CNN, M3 YOLOv8n. Thí nghiệm chỉ gồm **E1** (kết quả chính: train/val/test trên PIO) và **E2** (kết quả test chia theo mật độ, chuồng, tuần).

**Chỉ dùng PIO.** Không dùng bộ dữ liệu nào khác (Chicks4FreeID, ảnh nền COCO...), không thêm thí nghiệm khác. Đừng mang code hay quy ước của `D:\Project_CV` (giai đoạn A/B, `am_kho.txt`, `khai_thac`...) sang đây. Tài liệu không nhắc tới "bài 2" hay các bộ dữ liệu khác.

**Không sửa dataset gốc** (yêu cầu của giảng viên). `Datasets/PIO` là bản gốc của tác giả, kể cả 5 khung kích thước 0, `classes.txt`, `dataset.yaml`, hai file `.cache`. Code chỉ đọc, không ghi gì vào đó; khung lỗi được bỏ lúc đọc (`C.doc_gt`). Tài liệu không cần nêu phần nhãn lỗi này.

Tài liệu chính:
- [README.md](README.md): bài toán, cài môi trường, lấy dữ liệu, cách chia tập, thống kê các tập, thí nghiệm.
- [pipeline/README.md](pipeline/README.md): quy ước chung cho ba mô hình: quy tắc dữ liệu, định dạng file dự đoán bắt buộc, quy trình chấm, lưu ý kỹ thuật từng mô hình.
- [Pipeline.md](Pipeline.md): bản thiết kế (phạm vi, dữ liệu, ba mô hình, thí nghiệm E1, E2, bảng kết quả mục 8 điền sau khi chạy, Hạn chế).

## Viết sao cho giống sinh viên làm

- **Code:** giống các script đang có: đơn giản, đi thẳng vào việc, tên hàm và biến tiếng Việt không dấu (`doc_ds`, `chon_nguong`, `trong_so`...), comment ngắn tiếng Việt không dấu. Không thêm class, lớp trừu tượng, type hint, docstring dài, framework logging, config phức tạp hay test nếu không thật sự cần. Dùng `argparse` + lệnh con giống các file hiện có.
- **Tài liệu, báo cáo, slide:** tiếng Việt có dấu, câu ngắn, tự nhiên. Tránh văn hoa mỹ, câu sáo rỗng, không dùng emoji. Giữ cách trình bày bằng bảng và gạch đầu dòng như `Pipeline.md`.
- **Số liệu:** chỉ ghi số đo thật từ `ket_qua/`. Chưa chạy thì để trống hoặc ghi "chưa có", không tự bịa. Kết quả xấu cũng ghi đúng và nêu ở phần Hạn chế.

## Cách chạy

Mọi lệnh chạy từ thư mục gốc `D:\CV_chicken`, đã `activate` `.venv` (Python 3.11). Các script import nhau trực tiếp (`import cau_hinh as C`) nên chạy bằng đường dẫn file, không dùng `python -m`. Không có build, lint hay bộ test.

```bash
# Du lieu (thanh vien chi can 2 lenh kiem tra sau khi co Datasets/PIO ban goc)
python preprocessing/tien_xu_ly.py kiem_tra_md5   # phai in: GIONG BAN NHOM DA DUNG
python preprocessing/tien_xu_ly.py kiem_tra       # phai in: KHONG CO LOI
# preprocessing/chia_tap.py da chay mot lan (seed 0), khong chay lai

# Cham diem (giong het cho ca ba mo hinh)
python pipeline/danh_gia.py kiem_tra    --du_doan <file .json>                          # phai in: KIEM TRA: DAT
python pipeline/danh_gia.py chon_nguong --du_doan ket_qua/du_doan/m2_chinh_val.json --mo_hinh m2
python pipeline/danh_gia.py do          --du_doan ket_qua/du_doan/m2_chinh_test.json --mo_hinh m2 --nhom   # E1 + E2
python pipeline/danh_gia.py tong_hop
```

Môi trường: `pandas` 2.2.3 và `scikit-learn` 1.6.1 được khóa cố ý vì Windows Application Control trên một số máy chặn DLL bản mới; **không nâng cấp**. Train lâu thì chạy nền và ghi log vào `ket_qua/*.log`. Mỗi người train trên máy riêng; đồ án không so sánh tốc độ, tài liệu không ghi cấu hình máy.

## Kiến trúc

- **Phần chung (không tự sửa, cần sửa thì báo cả nhóm):** `splits/` (cách chia đã khóa), [pipeline/cau_hinh.py](pipeline/cau_hinh.py), [pipeline/danh_gia.py](pipeline/danh_gia.py), [preprocessing/tien_xu_ly.py](preprocessing/tien_xu_ly.py), [preprocessing/chia_tap.py](preprocessing/chia_tap.py).
- **Code mô hình** mỗi người tự viết trong `pipeline/`, tên bắt đầu bằng mã mô hình: `m1_hog_svm.py`, `m2_frcnn.py`, `m3_yolo.py`. Notebook: `m1_train.ipynb`, `colab_m3_train.ipynb`. Demo Gradio: `demo.py`.
- **Dùng file danh sách ảnh, không dùng thư mục.** Mỗi tập là file `.txt` chứa đường dẫn ảnh tính từ thư mục gốc. `C.doc_ds(ten)` tìm `ten` như đường dẫn, rồi `splits/{ten}.txt`, rồi `ket_qua/du_lieu/{ten}.txt`. Nhãn YOLO: đổi `/images/` cuối cùng thành `/labels/`, đuôi thành `.txt`; `C.doc_gt(anh)` trả về khung pixel `[x1, y1, x2, y2]`, đã bỏ khung kích thước 0.
- **Thư mục `train`/`val` trong `Datasets/PIO/images` là cách chia của tác giả, không dùng** (59/452 ảnh val trùng train). Ba tập dùng chung: `train` (1.076 ảnh), `val` (208 ảnh), `test` (203 ảnh, chỉ chạy một lần). Chia theo nhóm ảnh gần giống (MD5 hoặc tương quan ảnh xám 64×36 > 0,85), phân tầng chuồng–tuần, 70/15/15. `splits/pio_md5.txt` để kiểm tra ảnh, `splits/chia_tap.json` lưu tham số và tập của từng ảnh.
- **File dự đoán:** lưu bằng `C.luu_du_doan(C.ten_du_doan(mo_hinh, nhan, ds), kq, mo_hinh=..., ds=...)` → `ket_qua/du_doan/{mo_hinh}_{nhan}_{ds}.json`. Khóa là đúng chuỗi trong file danh sách, đủ mọi ảnh; khung trên ảnh gốc 1920×1080; lưu mọi khung từ điểm rất thấp, không tự lọc ngưỡng. `C.MAX_DET = 1500` là bắt buộc (ảnh có tới 1.151 con): M2 đặt `box_detections_per_img`, M3 đặt `max_det`. Mô hình chính dùng nhãn `chinh` để `tong_hop` tìm được.
- **`ket_qua/tham_so.json`** là nơi duy nhất lưu tham số đã chọn (epoch, `C`, ngưỡng, đường dẫn trọng số, val đã dùng). Ghi bằng `C.ghi_tham_so(...)`, mỗi người chỉ ghi mục của mình (`m1*`, `m2*`, `m3*`); mục `anh` là ngưỡng ảnh quá tối/quá mờ cho demo (tính trên tập `train`). Khi merge giữ mục của cả ba người.
- Thư viện tự đọc nhãn YOLO và ghi file vào thư mục dữ liệu (ultralytics ghi `.cache`) thì không train thẳng trên `Datasets/PIO`: M3 chép ảnh và nhãn đã lọc sang `ket_qua/du_lieu/m3_yolo/` (`chuan_bi_du_lieu_yolo`) rồi train trên bản chép.

## Nguyên tắc thực nghiệm

- Chỉ train trên `train`, chọn tham số trên `val`. **Không dùng ảnh test** cho bất cứ việc gì trước bước test cuối (`chon_nguong` tự từ chối file có ảnh ngoài `val`).
- **Cả ba mô hình dùng chung `val`,** không ai tự tách val khác. Mô hình cuối là mô hình đã train trên `train` với tham số tốt nhất trên `val`, không train lại.
- Ngưỡng đếm chỉ chọn bằng `danh_gia.py chon_nguong` trên `val` (MAE nhỏ nhất). Test chạy một lần; không chỉnh gì sau khi xem kết quả test.
- Mọi bước dùng seed 0, mỗi mô hình train một lần (không chạy nhiều seed).
- Không chạy lại `chia_tap.py`: chia lại thì test đổi, kết quả cũ không so được.
- Không commit `Datasets/`, `*.zip`, `*.rar`, trọng số, file dự đoán, `ket_qua/du_lieu/` (`.gitignore` đã chặn); gửi qua Google Drive. Commit code, `splits/`, `ket_qua/tham_so.json`, `ket_qua/bao_cao/`.
