# Pipeline: đếm gà trong chuồng trên bộ PIO

Đồ án chỉ dùng một bộ dữ liệu là PIO, giữ nguyên bản gốc của tác giả. Lệnh chạy nằm ở `README.md` (dữ liệu, chia tập) và `pipeline/README.md` (quy ước chung và cách chấm). Mỗi thành viên tự viết code cho mô hình của mình; phần chung gồm dữ liệu, cách chia tập và cách đánh giá.

## 1. Bài toán

**Cho một ảnh chụp từ camera trần chuồng gà, đếm số con gà trong ảnh.** Số gà được lấy bằng cách phát hiện từng con (khoanh bounding box) rồi đếm số khung. So sánh ba thế hệ mô hình phát hiện: M1 HOG + SVM, M2 Faster R-CNN, M3 YOLOv8n.

| Thành phần    | Mô tả                                                                                                     |
| ------------- | --------------------------------------------------------------------------------------------------------- |
| Đầu vào       | Một ảnh tĩnh chụp từ trên xuống trong chuồng gà thịt công nghiệp                                          |
| Đầu ra        | **Số gà trong ảnh**, kèm khung của từng con (x1, y1, x2, y2, độ tin cậy) để kiểm tra mô hình đếm đúng chỗ |
| Chỉ số chính  | **MAE số gà** trên tập test: sai số tuyệt đối trung bình giữa số đếm và số thật của từng ảnh              |
| Chỉ số phụ    | MAPE, độ lệch số đếm, Precision, Recall, mAP50, mAP50–95                                                  |
| Phạm vi       | Gà thịt lông trắng, tuần tuổi 1–6, camera trần, đúng như ảnh trong PIO                                    |
| Ngoài phạm vi | Gà màu, nuôi ngoài trời, ảnh chụp ngang, video, đếm toàn chuồng từ nhiều camera                           |

**Quy ước đếm:** theo nhãn của PIO, đếm mọi con gà nhìn thấy trong khung hình, kể cả con bị khuất một phần hoặc ở mép ảnh. Mỗi ảnh đếm độc lập.

## 2. Dữ liệu PIO

| Thuộc tính     | Giá trị                                                                                                 |
| -------------- | ------------------------------------------------------------------------------------------------------- |
| Nguồn          | [PIO – Zenodo](https://doi.org/10.5281/zenodo.16686320), CC BY 4.0                                      |
| Số ảnh         | 1.487 (chuồng thương mại `C` 1.005, chuồng thử nghiệm `P` 463, ảnh `K` 19)                              |
| Kích thước ảnh | 1920×1080 (1.452 ảnh) và 1920×1088 (35 ảnh)                                                             |
| Số gà mỗi ảnh  | Thấp nhất 1, trung vị 179, cao nhất **1.151**                                                           |
| Kích thước gà  | Cạnh dài trung vị 57 px, phân vị 5–95 là 28–133 px. Gà tuần 1 khoảng 30–40 px, tuần 6 khoảng 100–110 px |
| Nhãn           | YOLO, một lớp (`Pollo`), khoảng 327 nghìn con                                                           |

- Camera trần cao khoảng 2 m, ống kính góc rộng, ảnh méo ở mép, có đóng dấu thời gian.
- Không có ảnh nào không có gà.
- **Có 122 nhóm ảnh trùng hệt nhau;** 59/452 ảnh `val` gốc trùng hệt một ảnh `train` gốc. Vì vậy không dùng cách chia `train`/`val` có sẵn.
- Nhãn đáng tin: các cặp ảnh trùng có độ đồng thuận nhãn trung vị F1 = 0,989.

## 3. Tiền xử lý và chia tập

**Không sửa dataset gốc.** Mọi bước chỉ đọc `Datasets/PIO`, không ghi gì vào đó.

| Bước              | Cách làm                                                                                                                                                                               |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Gom nhóm ảnh      | Hai ảnh cùng nhóm nếu trùng MD5 hoặc tương quan ảnh xám 64×36 trên 0,85 (gom bắc cầu). Được 1.015 nhóm, nhóm lớn nhất 101 ảnh. Cả nhóm luôn vào cùng một tập                          |
| Chia train/val/test | Một bước, tỉ lệ mục tiêu 70/15/15, phân tầng theo chuồng–tuần, seed 0 (`preprocessing/chia_tap.py`). Ảnh `K` không có tuần nên vào hết train                                       |
| Kiểm tra          | Tương quan lớn nhất giữa hai tập: test–train 0,847, val–train 0,848, test–val 0,848. Không có ảnh gần trùng nào nằm ở hai tập                                                         |

| Tập   | File        | Số ảnh | Số con  | Tỉ lệ | Dùng để                                           |
| ----- | ----------- | ------ | ------- | ----- | ------------------------------------------------- |
| Train | `train.txt` | 1.076  | 232.642 | 72,4% | Train cả ba mô hình                               |
| Val   | `val.txt`   | 208    | 47.063  | 14,0% | Chọn tham số (`C`, số epoch) và ngưỡng đếm        |
| Test  | `test.txt`  | 203    | 47.578  | 13,7% | Đánh giá một lần (E1, E2)                         |

- **Chia theo nhóm** vì PIO có nhiều ảnh trùng hoặc gần trùng (khung hình liên tiếp). Chia từng ảnh thì ảnh gần trùng lọt cả vào train lẫn test, MAE bị thấp giả.
- **Phân tầng theo chuồng–tuần** vì số gà và kích thước gà thay đổi mạnh theo tuần tuổi. Tập nào cũng có đủ các tuần, nên MAE trên val và test đại diện cho cả bộ.
- **Cả ba mô hình dùng chung một val.** Ba mô hình cùng train, cùng val, cùng test thì khác biệt kết quả chỉ còn do mô hình.
- Train hơi quá 70% vì ảnh `K` vào hết train và có nhóm ảnh rất lớn không chia nhỏ được.

Không có bước xử lý ảnh riêng (không thu nhỏ trước, không chỉnh sáng, không CLAHE). Đổi kích thước và tăng cường dữ liệu do từng mô hình làm khi train, để ảnh lúc suy luận được xử lý giống hệt lúc train.

## 4. Pipeline huấn luyện

1. **Train:** mỗi thành viên train mô hình của mình trên `train`, chọn tham số (M1 chọn `C`; M2, M3 chọn số epoch) trên `val`.
2. **Chọn ngưỡng đếm:** ngưỡng tin cậy của **cả ba** được chọn bằng cùng một lệnh (`danh_gia.py chon_nguong`) trên `val`, theo MAE đếm, không dùng ngưỡng mặc định. Lệnh này từ chối nếu file dự đoán có ảnh ngoài `val`.
3. **Mô hình cuối:** là mô hình đã train trên `train` với tham số tốt nhất trên val (M2, M3: trọng số của epoch tốt nhất). Không train lại.
4. **Đánh giá:** chạy cả ba đúng một lần trên test, chấm bằng cùng một script. Không quay lại chỉnh tham số sau khi đã xem kết quả test.

**Seed ngẫu nhiên:** mọi bước dùng seed 0 và chỉ chạy một lần.

| Bước                                  | Nơi đặt                                                     |
| ------------------------------------- | ----------------------------------------------------------- |
| Chia train/val/test                   | `preprocessing/chia_tap.py` (`--seed`)                      |
| M1 · HOG + SVM (lấy mẫu, `LinearSVC`) | `pipeline/m1_cai_tien.py` (`SEED`)                          |
| M2 · Faster R-CNN                     | `pipeline/m2_frcnn.py` (`random.seed`, `torch.manual_seed`) |
| M3 · YOLOv8n                          | `pipeline/m3_yolo.py` (`--seed`)                            |

Mỗi người train trên máy của mình. Đồ án chỉ so sánh kết quả đếm, không so sánh tốc độ, nên máy khác nhau không ảnh hưởng.

## 5. Pipeline suy luận (mỗi ảnh)

| Bước | Việc                                                                                                                                                       |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| B1   | Nhận ảnh (.jpg, .png) hoặc cả thư mục; chọn mô hình (`M1`, `M2`, `M3`, mặc định `M3`; mô hình chưa có trọng số/ngưỡng bị vô hiệu hóa)                      |
| B2   | Kiểm tra ảnh quá tối (độ sáng trung bình) hoặc quá mờ (phương sai Laplacian). Ngưỡng = 80% giá trị nhỏ nhất trên tập train, nên không chặn nhầm ảnh hợp lệ |
| B3   | Phát hiện trên nguyên ảnh, không chia ô (chỉ nạp một mô hình tại một thời điểm để tránh tràn VRAM)                                                         |
| B4   | Giữ khung có độ tin cậy từ ngưỡng đã chọn trên val (`tham_so.json`) trở lên; trên demo hỗ trợ thanh trượt để thử đổi ngưỡng trực tiếp                      |
| B5   | Vẽ khung mảnh (mặc định ẩn chữ độ tin cậy để tránh che gà ở ảnh đông, có tùy chọn bật nếu cần), số gà = số khung; xuất JSON và CSV kèm độ tin cậy          |

## 6. Ba mô hình

Mỗi thành viên tự cài đặt mô hình của mình. Các tham số dưới đây là **gợi ý** từ lần chạy thử, mỗi người tự chọn lại trên val và ghi lý do vào báo cáo. Bắt buộc chung: đầu ra đúng định dạng trong `pipeline/README.md`, cho phép ít nhất 1.500 khung mỗi ảnh, ngưỡng chọn bằng `danh_gia.py chon_nguong`.

|           | M1 · HOG + SVM                                            | M2 · Faster R-CNN                                | M3 · YOLOv8n                            |
| --------- | --------------------------------------------------------- | ------------------------------------------------ | --------------------------------------- |
| Thế hệ    | Cổ điển                                                   | Hai giai đoạn                                    | Một giai đoạn                           |
| Ý tưởng   | Trượt cửa sổ, đặc trưng thủ công, phân loại từng cửa sổ   | Đề xuất vùng trước, phân loại và chỉnh khung sau | Dự đoán khung và lớp trong một lần chạy |
| Điểm mạnh | Dễ giải thích, không cần GPU                              | Hai bước dễ giải thích                           | Gọn, chính xác nhất khi chạy thử        |
| Điểm yếu  | Gà nhìn từ trên xuống quay đủ hướng nên HOG khó học       | Tốn bộ nhớ khi ảnh đông                          | Gà chồng nhau bị NMS loại bớt           |

**M1 · HOG + SVM**

- 3 cửa sổ: vuông 64×64, ngang 72×56, dọc 56×72, mỗi cửa sổ một `LinearSVC`. Mẫu dương chọn cửa sổ theo tỉ lệ khung thật (ngưỡng 1,14).
- Mẫu dương: tối đa 30 con mỗi ảnh, thêm lật ngang, lật dọc, xoay 90° và 270°. Mẫu âm gấp 2 lần.
- Đặc trưng mỗi khối 16×16: HOG 36 số (ô 8×8, khối 2×2, 9 hướng, `transform_sqrt`) + độ sáng 2 số (trung bình, độ lệch chuẩn sau khi chuẩn hóa theo ảnh) + màu HSV 3 số.
- Khai thác mẫu âm khó 3 vòng trên ảnh train (tối đa 60 mẫu mỗi ảnh). Thử `C` = 0,001; 0,01; 0,1.
- Phát hiện: kim tự tháp ảnh hệ số 1,25, tỉ lệ 0,41–2,44, NMS IoU 0,4.

**M2 · Faster R-CNN**

| Tham số                  | Giá trị                                                                   |
| ------------------------ | ------------------------------------------------------------------------- |
| Mô hình gốc              | `fasterrcnn_resnet50_fpn` (torchvision), trọng số COCO, đầu dự đoán 2 lớp |
| Kích thước ảnh           | Cạnh ngắn 540, cạnh dài 960 (cạnh ngắn 800 cần khoảng 10,75 GB VRAM)      |
| Tối ưu                   | SGD, lr 0,005, momentum 0,9, batch 2, 20 epoch, mixed precision           |
| `box_detections_per_img` | 1500 (**bắt buộc**, mặc định 100 sẽ chặn số gà)                           |
| Tăng cường               | Lật ngang, lật dọc, đổi độ sáng, độ bão hòa, sắc độ                       |

**M3 · YOLOv8n**

| Tham số                        | Giá trị                                                                         |
| ------------------------------ | ------------------------------------------------------------------------------- |
| Trọng số ban đầu               | `yolov8n.pt` (COCO)                                                             |
| Kích thước ảnh / batch / epoch | 960 / 6 / 60                                                                    |
| `max_det`                      | 1500 (**bắt buộc**, mặc định 300 sẽ chặn số gà)                                 |
| IoU của NMS                    | 0,6; có thể thử 0,5–0,7 trên val                                                |
| Tăng cường                     | `hsv_h=0.05`, `hsv_s=0.9`, `hsv_v=0.4`, `flipud=0.5`, `fliplr=0.5`, `scale=0.7` |

## 7. Thí nghiệm

| Thí nghiệm             | Nội dung                                                                               | Mô hình    |
| ---------------------- | -------------------------------------------------------------------------------------- | ---------- |
| **E1 – Kết quả chính** | Train trên `train`, chọn tham số và ngưỡng trên `val`, test một lần trên `test`        | M1, M2, M3 |
| **E2 – Theo nhóm**     | Chia kết quả test của E1 theo mật độ (≤ 100, 101–300, trên 300 con), chuồng, tuần tuổi | M1, M2, M3 |

**Chỉ số:** **MAE số gà (chỉ số chính)**, MAPE, độ lệch số đếm (trung bình số đếm − số thật); Precision, Recall (IoU 0,5), mAP50, mAP50–95. Báo cả mAP vì một ảnh có thể đếm đúng số lượng nhưng khung sai chỗ.

## 8. Kết quả

### 8.1. Tham số và ngưỡng đã chọn (điền từ `ket_qua/tham_so.json`)

Cả ba train trên `train`, chọn tham số và ngưỡng trên `val` (208 ảnh).

| Mô hình | Tham số | Ngưỡng | MAE val |
| ------- | ------- | ------ | ------- |
| M1      | `C` = 0,1 (3 cửa sổ, HOG+sáng+HSV, 3 vòng HNM) | 0,229 | 70,88 |
| M2      | Epoch 16/20 (mAP50–95 val 0,584) | 0,520 | 25,46 |
| M3      | Epoch 56/60 (mAP50–95 val 0,699) | 0,394 | 10,52 |

M1 chọn `C` trên val (`m1_caitien_train.ipynb`):

| `C`   | Ngưỡng | MAE val |
| ----- | ------ | ------- |
| 0,001 | 0,332  | 71,33   |
| 0,01  | 0,224  | 71,20   |
| 0,1   | 0,229  | **70,88** |

### 8.2. E1 – Kết quả chính trên test (điền sau khi chạy, `danh_gia.py tong_hop`)

| Mô hình           | MAE | MAPE | Độ lệch | Precision | Recall | mAP50 | mAP50–95 |
| ----------------- | --- | ---- | ------- | --------- | ------ | ----- | -------- |
| M1 · HOG + SVM    | 70,23 | 66,1% | −14,58 | 0,542 | 0,508 | 0,500 | 0,194 |
| M2 · Faster R-CNN | 26,37 | 9,8% | −14,54 | 0,927 | 0,869 | 0,879 | 0,582 |
| M3 · YOLOv8n      | 12,05 | 5,1% | +0,41 | 0,936 | 0,938 | 0,963 | 0,702 |

### 8.3. E2 – Theo nhóm (điền sau khi chạy)

|     | MAE ≤ 100 con | MAE 101–300 | MAE trên 300 | MAE chuồng C | MAE chuồng P |
| --- | ------------- | ----------- | ------------ | ------------ | ------------ |
| M1  | 49,01 | 69,90 | 99,07 | 79,16 | 52,87 |
| M2  | 9,05 | 9,82 | 65,93 | 36,51 | 6,68 |
| M3  | 4,12 | 8,22 | 26,48 | 17,12 | 2,20 |

MAE theo tuần tuổi (test):

|     | Tuần 1 | Tuần 2 | Tuần 3 | Tuần 4 | Tuần 5 | Tuần 6 |
| --- | ------ | ------ | ------ | ------ | ------ | ------ |
| Số ảnh | 41 | 36 | 36 | 48 | 7 | 35 |
| M1  | 90,15 | 81,03 | 67,36 | 66,54 | 33,14 | 51,20 |
| M2  | 71,37 | 35,39 | 12,33 | 5,56 | 4,29 | 11,77 |
| M3  | 23,22 | 16,42 | 9,75 | 4,06 | 4,71 | 9,26 |

### 8.4. M1 trước và sau cải tiến (test)

| M1                | MAE val | MAE test | MAPE | Độ lệch | Precision | Recall | mAP50 | mAP50–95 |
| ----------------- | ------- | -------- | ---- | ------- | --------- | ------ | ----- | -------- |
| Bản gốc (1 cửa sổ, HOG) | 99,42 | 106,90 | 121,8% | −13,83 | 0,319 | 0,301 | 0,205 | 0,048 |
| Bản cải tiến      | 70,88 | 70,23 | 66,1% | −14,58 | 0,542 | 0,508 | 0,500 | 0,194 |

## 9. Nhận xét và kết luận

- M3 tốt nhất ở mọi chỉ số (MAE 12,05), M2 thứ hai (26,37), M1 kém xa (70,23).
- Bản cải tiến giúp M1 giảm MAE test từ 106,90 xuống 70,23 và tăng mAP50 từ 0,205 lên 0,500, nhưng vẫn sai gần gấp 3 lần M2.
- Với M1, giá trị `C` ảnh hưởng ít (MAE val 70,88–71,33).
- Cả ba sai nhiều nhất ở ảnh trên 300 con và ở tuần 1 (gà nhỏ, đông).
- M1 đếm thiếu ở chuồng C (lệch −46,70) và đếm thừa ở chuồng P (+47,80); độ lệch chung nhỏ (−14,58) chỉ vì hai bên bù trừ nhau.

## 10. Hạn chế

- **Chỉ có gà thịt lông trắng trong chuồng công nghiệp.** Mô hình chưa được kiểm tra với gà màu hay khu nuôi ngoài trời.
- **PIO ảnh nào cũng có gà,** nên chưa đo được báo nhầm trên ảnh không có gà hoặc ảnh không liên quan.
- **PIO không tách được theo camera,** nên train và test có thể cùng góc camera. Kết quả có thể kém hơn khi gặp chuồng mới.
- **Chỉ có ảnh từ trên xuống;** ảnh chụp ngang nằm ngoài phạm vi.
- **M1 sai số còn lớn** (MAPE 66,1%), chưa dùng được để đếm thực tế.
- **Ảnh rất đông (trên 300 con) và gà tuần 1** là điểm yếu chung của cả ba mô hình.

## 11. Tài liệu tham khảo

- [Boniche và cộng sự (2026). PIO, A Large-Scale Dataset for Broiler Chicken Detection under Real Poultry Farming Conditions. Scientific Data](https://www.nature.com/articles/s41597-026-07114-5)
- [PIO dataset – Zenodo](https://doi.org/10.5281/zenodo.16686320)
- [Mã nguồn của tác giả PIO – GitHub](https://github.com/YESUBZERO/MONZAD-OPI5)
- [A Lightweight Deep Learning Model for Broiler Population Monitoring on an Edge AI Platform. _Poultry_, 2026](https://doi.org/10.3390/poultry5030036)
- Dalal và Triggs (2005). Histograms of Oriented Gradients for Human Detection. _CVPR_.
- Ren và cộng sự (2015). Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. _NeurIPS_.
