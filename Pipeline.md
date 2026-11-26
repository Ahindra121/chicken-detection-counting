# Pipeline bài 1: phát hiện và đếm gà, chỉ dùng PIO

Bài 1 là bản rút gọn của pipeline đầy đủ (bài 2): train, chọn tham số và test đều trên bộ PIO. Không dùng Chicks4FreeID và ảnh nền COCO. Cách chia PIO giống hệt bài 2, nên kết quả hai bài so được với nhau. Lệnh chạy nằm ở `README.md` (dữ liệu, tiền xử lý) và `pipeline/README.md` (quy ước chung và cách chấm). Mỗi thành viên tự viết code cho mô hình của mình; phần chung chỉ gồm dữ liệu, cách chia tập và cách đánh giá.

## 1. Bài toán

Hệ thống **phát hiện từng con gà trong ảnh chụp từ camera trần chuồng nuôi, khoanh bounding box quanh mỗi con và trả về số gà trong ảnh**. So sánh ba thế hệ mô hình phát hiện: M1 HOG + SVM, M2 Faster R-CNN, M3 YOLOv8n.

| Thành phần | Mô tả |
| --- | --- |
| Đầu vào | Một ảnh tĩnh chụp từ trên xuống trong chuồng gà công nghiệp |
| Đầu ra | Danh sách khung của từng con gà (x, y, rộng, cao, độ tin cậy) và **số gà = số khung** |
| Phạm vi | Gà thịt lông trắng, tuần 1–6, camera trần (PIO) |
| Ngoài phạm vi | Gà màu, khu nuôi ngoài trời, ảnh chụp ngang, gà nuôi chung với vịt, video, đếm toàn chuồng |

**Quy ước đếm:** theo nhãn của PIO, khoanh mọi con gà nhìn thấy trong khung hình, kể cả con bị khuất một phần hoặc ở mép ảnh. Mỗi ảnh đếm độc lập.

## 2. Dữ liệu PIO

| Thuộc tính | Giá trị |
| --- | --- |
| Nguồn | [PIO – Zenodo](https://doi.org/10.5281/zenodo.16686320), CC BY 4.0 |
| Số ảnh | 1.487 (chuồng thương mại `C` 1.005, chuồng thử nghiệm `P` 463, ảnh `K` 19) |
| Kích thước ảnh | 1920×1080 (1.452 ảnh) và 1920×1088 (35 ảnh) |
| Số gà mỗi ảnh | Thấp nhất 1, trung vị 179, cao nhất **1.151** |
| Kích thước gà | Cạnh dài trung vị 57 px, phân vị 5–95 là 28–133 px. Gà tuần 1 khoảng 30–40 px, tuần 6 khoảng 100–110 px |
| Nhãn | YOLO, một lớp. Sau khi dọn còn 327.283 khung |

- Camera trần cao khoảng 2 m, ống kính góc rộng, ảnh méo ở mép, có đóng dấu thời gian.
- Không có ảnh nào không có gà.
- **Có 122 nhóm ảnh trùng hệt nhau;** 59/452 ảnh `val` gốc trùng hệt một ảnh `train` gốc. Vì vậy không dùng cách chia `train`/`val` có sẵn.
- Nhãn đáng tin: các cặp ảnh trùng có độ đồng thuận nhãn trung vị F1 = 0,989.

## 3. Tiền xử lý và chia tập

| Bước | Cách làm |
| --- | --- |
| Dọn nhãn | Bỏ 5 khung rộng 0 px, cao 1–2 px (lỗi bấm nhầm khi gán nhãn, không phải con gà; 1 khung thuộc test). Xóa `classes.txt` thừa và 2 file `.cache` cũ; viết lại `dataset.yaml`. **Ảnh không bị sửa** |
| Tìm ảnh trùng | MD5 từng ảnh và tương quan ảnh xám 64×36 |
| Chia train/test | Gom ảnh trùng MD5 hoặc tương quan trên 0,85 thành nhóm (1.015 nhóm), cả nhóm vào cùng một tập. Tách 15% làm test, phân tầng theo chuồng–tuần. Ảnh `K` chỉ vào train |
| Kiểm tra | Tương quan lớn nhất giữa một ảnh test và một ảnh train là 0,850, tức không có ảnh gần trùng nào nằm ở cả hai tập |

| Tập | Số ảnh | Số con | Dùng để |
| --- | --- | --- | --- |
| Train (`pio_train`) | 1.256 | 277.024 | Phần train, val được tách từ đây |
| Test (`pio_test`) | 231 | 50.259 | Đánh giá một lần |

**Val tách từ train, dùng chung cho cả ba mô hình.** Ban đầu chỉ chia train/test, để mô hình nào không cần val vẫn học được toàn bộ phần train. Cả ba mô hình đều cần val (M1 chọn `C` của SVM; M2, M3 chọn số epoch; cả ba chọn ngưỡng đếm), nên nhóm thống nhất tách **một** val chung từ `pio_train`. Ba mô hình cùng train, cùng val, cùng test thì khác biệt kết quả chỉ còn do mô hình.

| Tập | File | Số ảnh | Số con | Tỉ lệ trên toàn bộ |
| --- | --- | --- | --- | --- |
| Train | `goi_y_train_con` | 1.066 | 237.030 | 71,7% |
| Val | `goi_y_val` | 190 | 39.994 | 12,8% |
| Test | `pio_test` | 231 | 50.259 | 15,5% |

Val là 15% của `pio_train`, tách cùng cách với test: theo nhóm ảnh gần giống, phân tầng theo chuồng–tuần (seed 1). Tương quan lớn nhất val–phần còn lại là 0,849, tức không có ảnh gần trùng nằm ở cả train và val. Riêng E2 tách val từ chuồng P (mục 7).

Không có bước xử lý ảnh riêng (không thu nhỏ trước, không chỉnh sáng, không CLAHE). Đổi kích thước và tăng cường dữ liệu do từng mô hình làm khi train, để ảnh lúc suy luận được xử lý giống hệt lúc train.

## 4. Pipeline huấn luyện

1. **Train:** mỗi thành viên train mô hình của mình trên `goi_y_train_con`, chọn tham số (M1 chọn `C`; M2, M3 chọn số epoch) trên `goi_y_val`.
2. **Chọn ngưỡng đếm:** ngưỡng tin cậy của **cả ba** được chọn bằng cùng một lệnh (`danh_gia.py chon_nguong`) trên `goi_y_val`, theo MAE đếm, không dùng ngưỡng mặc định. Lệnh này từ chối nếu val có ảnh test.
3. **Mô hình cuối:** là mô hình đã train trên `goi_y_train_con` với tham số tốt nhất trên val (M2, M3: trọng số của epoch tốt nhất). Không train lại.
4. **Đánh giá:** chạy cả ba đúng một lần trên test, chấm bằng cùng một script. Không quay lại chỉnh tham số sau khi đã xem kết quả test.

Máy nhóm: RTX 4050 6 GB, RAM 16 GB. Chỉ chạy một việc nặng mỗi lúc.

## 5. Pipeline suy luận (mỗi ảnh)

| Bước | Việc |
| --- | --- |
| B1 | Nhận ảnh (.jpg, .png) hoặc cả thư mục; chọn mô hình (`M1`, `M2`, `M3`, mặc định `M3`; mô hình chưa có trọng số/ngưỡng bị vô hiệu hóa) |
| B2 | Kiểm tra ảnh quá tối (độ sáng trung bình) hoặc quá mờ (phương sai Laplacian). Ngưỡng = 80% giá trị nhỏ nhất trên tập train, nên không chặn nhầm ảnh hợp lệ |
| B3 | Phát hiện trên nguyên ảnh, không chia ô (chỉ nạp một mô hình tại một thời điểm để tránh tràn VRAM) |
| B4 | Giữ khung có độ tin cậy từ ngưỡng đã chọn trên val (`tham_so.json`) trở lên; trên demo hỗ trợ thanh trượt để thử đổi ngưỡng trực tiếp |
| B5 | Vẽ khung mảnh (mặc định ẩn chữ độ tin cậy để tránh che gà ở ảnh đông, có tùy chọn bật nếu cần), số gà = số khung; xuất JSON và CSV kèm độ tin cậy |

## 6. Ba mô hình

Mỗi thành viên tự cài đặt mô hình của mình. Các tham số dưới đây là **gợi ý** từ lần chạy thử, mỗi người tự chọn lại trên val và ghi lý do vào báo cáo. Bắt buộc chung: đầu ra đúng định dạng trong `pipeline/README.md`, cho phép ít nhất 1.500 khung mỗi ảnh, ngưỡng chọn bằng `danh_gia.py chon_nguong`.

|  | M1 · HOG + SVM | M2 · Faster R-CNN | M3 · YOLOv8n |
| --- | --- | --- | --- |
| Thế hệ | Cổ điển | Hai giai đoạn | Một giai đoạn |
| Ý tưởng | Trượt cửa sổ, đặc trưng thủ công, phân loại từng cửa sổ | Đề xuất vùng trước, phân loại và chỉnh khung sau | Dự đoán khung và lớp trong một lần chạy |
| Điểm mạnh | Dễ giải thích, không cần GPU | Hai bước dễ giải thích | Nhanh, chính xác nhất khi chạy thử |
| Điểm yếu | Chậm; gà nhìn từ trên xuống quay đủ hướng nên HOG khó học | Tốn bộ nhớ khi ảnh đông | Gà chồng nhau bị NMS loại bớt |

**M1 · HOG + SVM**

- Ô dương 64×64 quanh từng con gà (tối đa 20 con mỗi ảnh, thêm bản lật ngang), ô âm gấp 3 lần ở vùng không có gà (IoU dưới 0,1).
- HOG (`skimage.feature.hog`): ô 8×8, khối 2×2, 9 hướng, 1.764 chiều. `LinearSVC`, thử `C` = 0,001; 0,01; 0,1.
- Khai thác mẫu âm khó 2 vòng trên ảnh train.
- Phát hiện: kim tự tháp ảnh hệ số 1,25, tỉ lệ 0,41–2,44 (gà 26–156 px), NMS IoU 0,3. Bài 2 quét thêm tỉ lệ nhỏ cho gà to của Chicks4FreeID; bài 1 không cần.

**M2 · Faster R-CNN**

| Tham số | Giá trị |
| --- | --- |
| Mô hình gốc | `fasterrcnn_resnet50_fpn` (torchvision), trọng số COCO, đầu dự đoán 2 lớp |
| Kích thước ảnh | Cạnh ngắn 540, cạnh dài 960 (cạnh ngắn 800 cần khoảng 10,75 GB VRAM) |
| Tối ưu | SGD, lr 0,005, momentum 0,9, batch 2, 20 epoch, mixed precision |
| `box_detections_per_img` | 1500 (**bắt buộc**, mặc định 100 sẽ chặn số gà) |
| Tăng cường | Lật ngang, lật dọc, đổi độ sáng, độ bão hòa, sắc độ |

**M3 · YOLOv8n**

| Tham số | Giá trị |
| --- | --- |
| Trọng số ban đầu | `yolov8n.pt` (COCO) |
| Kích thước ảnh / batch / epoch | 960 / 6 / 60 |
| `max_det` | 1500 (**bắt buộc**, mặc định 300 sẽ chặn số gà) |
| IoU của NMS | 0,6; có thể thử 0,5–0,7 trên val |
| Tăng cường | `hsv_h=0.05`, `hsv_s=0.9`, `hsv_v=0.4`, `flipud=0.5`, `fliplr=0.5`, `scale=0.7` |

## 7. Thí nghiệm

| Thí nghiệm | Nội dung | Mô hình |
| --- | --- | --- |
| **E1 – Trong miền** | Train PIO, test PIO | M1, M2, M3 |
| **E2 – Chéo chuồng** | Train chuồng P (385 ảnh chuồng P trong tập train; val tách từ chính 385 ảnh này, không dùng `goi_y_val` vì có ảnh chuồng C), test toàn bộ chuồng C (1.005 ảnh) | M3 |
| **E4 – Theo nhóm** | Mật độ (≤ 100, 101–300, trên 300 con), chuồng, tuần tuổi | M1, M2, M3 |
| **E5 – Vùng chuồng trống** | Vùng 320×320 không có gà cắt từ ảnh test; tỉ lệ vùng bị báo nhầm. Chỉ 103/231 ảnh test có vùng trống đủ lớn | M1, M2, M3 |
| **E6 – Bỏ từng kỹ thuật** | Có/không tăng cường màu; có/không CLAHE | M3 |

**Chỉ số:** Precision, Recall (IoU 0,5); mAP50, mAP50–95; **MAE, MAPE số gà (chỉ số chính cho phần đếm)**; độ lệch số đếm (trung bình số đếm − số thật); tốc độ (giây/ảnh, đo trên cùng một máy). Phải báo cả mAP và MAE: một ảnh có thể đếm đúng số lượng nhưng khung sai.

Bài 1 không có E3 (chéo bộ dữ liệu), E5 với ảnh COCO và vịt, và các biến thể E6 liên quan đến Chicks4FreeID, COCO.

## 8. Kết quả

### 8.1. Mốc từ lần chạy thử (train chỉ PIO, cách chia cũ)

Các lần chạy thử trước đây dùng cách chia 70/15/15 cũ và test trên 111 ảnh PIO, AP50 tính bằng script nội bộ. Số dưới đây chỉ là mốc tham khảo, không phải kết quả của bài 1.

| Mô hình | AP50 | Precision | Recall | MAPE | Tốc độ |
| --- | --- | --- | --- | --- | --- |
| M1 · HOG + SVM (250 ảnh train) | 0,276 | 0,39 | 0,35 | 58% | 13 giây/ảnh (CPU) |
| M2 · Faster R-CNN, 2 epoch | 0,614 | 0,77 | 0,63 | 52% | 0,13 giây/ảnh |
| M3 · YOLOv8n, 15 epoch | 0,949 | 0,92 | 0,92 | 9,5% | 0,04 giây/ảnh |

M2 khi đó mới chạy 2 epoch nên chưa hội tụ. Tác giả PIO báo YOLOv10n đạt mAP50 0,90 ở ảnh 640, nhưng đo trên `val` gốc có ảnh trùng `train`, nên không so trực tiếp.

### 8.2. Tham số và ngưỡng đã chọn (điền từ `ket_qua/tham_so.json`)

Cả ba train trên `goi_y_train_con`, chọn tham số và ngưỡng trên `goi_y_val` (190 ảnh).

| Mô hình | Tham số | Ngưỡng | MAE val |
| --- | --- | --- | --- |
| M1 | `C` = 0,001 (2 vòng HNM) | −0,381 | 95,81 |
| M2 | Epoch = 18 (chạy 20, mAP50–95 val 0,585) | 0,651 | 24,63 |
| M3 | Epoch = 56 | 0,381 | 12,54 |

### 8.3. Bảng kết quả chính trên test (điền sau khi chạy, `danh_gia.py tong_hop`)

| Mô hình | mAP50 | mAP50–95 | Precision | Recall | MAE | MAPE | Độ lệch | Vùng trống báo nhầm | Giây/ảnh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 · HOG + SVM | 0,138 | 0,034 | 0,272 | 0,230 | 91,24 | 58,1% | −33,47 | 37,9% (39/103) | 3,526** |
| M2 · Faster R-CNN | 0,880 | 0,571 | 0,930 | 0,866 | 28,58 | 10,3% | −14,90 | 1,0% (1/103) | 0,091 |
| M3 · YOLOv8n | 0,955 | 0,671 | 0,932 | 0,936 | 11,77 | 5,96% | +0,89 | 1,0% (1/103) | 0,048* |

*\* Tốc độ M3 hiện đo trên GPU Colab; sẽ chạy lại dự đoán `pio_test` trên cùng máy chung với M1, M2 để so sánh tốc độ cùng phần cứng.*

*\*\* M1 chạy trên CPU máy cá nhân, 8 tiến trình song song; số này là tổng thời gian chia số ảnh, không phải thời gian xử lý một ảnh. M2 đo trên GPU máy nhóm. Ba cột tốc độ chưa cùng phần cứng nên chỉ so được về bậc độ lớn.*

### 8.4. E2 và E4 (điền sau khi chạy)

| | MAE ≤ 100 con | MAE 101–300 | MAE trên 300 | MAE chuồng C | MAE chuồng P |
| --- | --- | --- | --- | --- | --- |
| M1 | 48,99 | 74,06 | 188,62 | 112,96 | 48,64 |
| M2 | 7,86 | 13,39 | 86,56 | 41,37 | 3,50 |
| M3 | 4,12 | 11,37 | 25,31 | 16,42 | 2,65 |

| E2 (M3) | mAP50 | MAE | MAPE |
| --- | --- | --- | --- |
| Train P, test C (epoch 48, ngưỡng 0,397; loại 2 ảnh P trùng MD5 với C) | 0,873 | 48,90 | 17,0% |

### 8.5. E6 – Bỏ từng kỹ thuật (M3 trên `pio_test`)

| Biến thể M3 | Epoch | Ngưỡng | mAP50 | mAP50–95 | MAE | MAPE | Độ lệch | Vùng trống báo nhầm | Giây/ảnh (Colab) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Chính (đủ tăng cường, không CLAHE) | 56 | 0,381 | 0,955 | 0,671 | 11,77 | 5,96% | +0,89 | 1,0% (1/103) | 0,048 |
| Không tăng cường màu (`hsv=0`) | 60 | 0,393 | 0,956 | 0,677 | 11,11 | 5,81% | +2,47 | 1,0% (1/103) | 0,045 |
| Có CLAHE (train/val/test) | 60 | 0,378 | 0,956 | 0,672 | 11,21 | 5,87% | +4,61 | 1,9% (2/103) | 0,105 |

## 9. Nhận xét và kết luận

- **M3 (YOLOv8n) tốt nhất ở mọi chỉ số:** MAE 11,77 (5,96%), mAP50 0,955, nhanh nhất. M2 đứng thứ hai (MAE 28,58), M1 kém xa (MAE 91,24).
- **Ảnh đông là chỗ khác biệt lớn nhất.** Ảnh trên 300 con: M3 MAE 25,31, M2 86,56, M1 188,62. M2 và M1 đếm thiếu nhiều ở các ảnh này.
- **M1 (HOG + SVM) không hợp với bài toán này.** Gà nhỏ, đông, chạm nhau và quay đủ hướng nên đặc trưng HOG khó phân biệt. M1 chỉ tìm được khoảng 1/4 số gà (Recall 0,230) và báo nhầm nhiều (Precision 0,272).
- **E2:** đổi chuồng làm M3 kém đi rõ (MAE 48,90 so với 16,42 khi test chuồng C ở E1).
- **E6:** bỏ tăng cường màu hay thêm CLAHE gần như không đổi kết quả; CLAHE còn làm chậm gấp đôi.
- **Kết luận:** chọn M3 làm mô hình chính cho demo.

## 10. Hạn chế

- **Chỉ có gà thịt lông trắng trong chuồng công nghiệp.** Mô hình chưa được kiểm tra với gà màu, gà ta hay khu nuôi ngoài trời. Lần chạy thử cho thấy mô hình train chỉ trên PIO gần như không nhận ra gà màu (AP50 0,008 trên Chicks4FreeID); bài 2 xử lý phần này.
- **Không train với ảnh nền,** nên chưa đo và chưa giảm báo nhầm trên ảnh không liên quan (ví dụ ảnh con mèo). Lần chạy thử: mô hình chỉ PIO báo nhầm trên 52% ảnh COCO.
- **PIO không tách được theo camera,** nên kết quả E1 có thể cao hơn khi gặp chuồng mới; E2 đo rủi ro này.
- **Chuồng cực đông:** gà che nhau nên vẫn đếm thiếu. M2 trên ảnh trên 300 con có MAE 86,56, đếm thiếu trung bình 80 con mỗi ảnh (Recall 0,796). Nặng nhất là chuồng C tuần 1: MAE 131,00, Recall 0,707. Có thể do M2 thu ảnh về cạnh ngắn 540, gà tuần 1 chỉ còn khoảng 15–20 px; chưa thử để xác nhận.
- **M1 cho kết quả kém** (Recall 0,230, báo nhầm 37,9% vùng trống). Nhóm chỉ thử 3 giá trị `C`, chưa thử đặc trưng khác ngoài HOG.
- **Tốc độ chưa đo cùng phần cứng:** M1 trên CPU 8 tiến trình, M2 trên GPU máy nhóm, M3 trên GPU Colab.
- **E2 và E6 chỉ làm với M3, mỗi biến thể chạy một lần,** nên chưa đo được độ dao động giữa các lần chạy.
- **Chưa có ảnh chuồng trống nguyên khung;** chỉ đo bằng vùng cắt, và chỉ 103/231 ảnh test có vùng trống đủ lớn.
- **Chỉ có ảnh từ trên xuống;** ảnh chụp ngang nằm ngoài phạm vi.

## 11. Tài liệu tham khảo

- [Boniche và cộng sự (2026). PIO, A Large-Scale Dataset for Broiler Chicken Detection under Real Poultry Farming Conditions. Scientific Data](https://www.nature.com/articles/s41597-026-07114-5)
- [PIO dataset – Zenodo](https://doi.org/10.5281/zenodo.16686320)
- [Mã nguồn của tác giả PIO – GitHub](https://github.com/YESUBZERO/MONZAD-OPI5)
- [A Lightweight Deep Learning Model for Broiler Population Monitoring on an Edge AI Platform. *Poultry*, 2026](https://doi.org/10.3390/poultry5030036)
- Dalal và Triggs (2005). Histograms of Oriented Gradients for Human Detection. *CVPR*.
- Ren và cộng sự (2015). Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. *NeurIPS*.
