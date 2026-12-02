# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603317
Link fork GitHub: https://github.com/kieubac2006-sudo/K5-L2-DAY18-KieuXuanBac-03317-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (GPU T4)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi chạy lệnh `python scripts/lab.py labels`, kết quả rà nhãn thu được như sau: tập `test_real` (24 ảnh, tổng 109 `car` và 21 `person`) giữ nguyên 129 box, chỉnh 1 box, thêm 0 box và xóa 13 box; tập `real_train` (30 ảnh, tổng 154 `car` và 11 `person`) giữ nguyên 151 box, chỉnh 14 box, thêm 0 box và xóa 12 box. Nhãn gốc do YOLO26x gán sẵn thường mắc các lỗi như gán nhầm người đang ngồi lái xe máy thành lớp `person`, nhận nhầm xe buýt thành `car`, hoặc vẽ khung chưa ôm sát phần nhìn thấy của xe bị che khuất. Trường hợp khó quyết định nhất khi rà nhãn là phân biệt phương tiện cỡ lớn ở xa và các xe đỗ nối đuôi bị che khuất một phần khiến kích thước phần nhìn thấy xấp xỉ ngưỡng 12×12 pixel, cần phóng to để đối chiếu ranh giới trước khi giữ hoặc xóa, tiêu biểu như trên ảnh `r011.jpg` và ảnh `r015.jpg`.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 68.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 43.4 | 61.1 | 25.6 | 87.2 |
| synth_only | 27.2 | 38.0 | 16.4 | 95.5 |

Kết quả cho thấy mô hình `synth_only` đạt tới 95.5 điểm trên tập ảnh mô phỏng nhưng giảm sâu xuống 27.2 điểm khi đánh giá trên ảnh thật, tạo ra khoảng cách miền dữ liệu (domain gap) lên tới 68.3 điểm AP50. Quan sát ảnh `results/synth_only_misses.jpg` (cụ thể ở vùng ảnh `r012.jpg` có điều kiện ánh sáng tối), mô hình bỏ sót nhiều người đi bộ và ô tô nhỏ ở khu vực bóng râm hoặc bị che khuất. Sự khác biệt rõ rệt giữa hai miền dữ liệu là ảnh mô phỏng từ CARLA có ánh sáng đồng đều, bề mặt vật thể sắc nét và ít nhiễu môi trường, trong khi ảnh đường phố thật có độ tương phản phức tạp, nhiều bóng đổ, chuyển động nhòe và bối cảnh lộn xộn hơn.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Quá trình thử nghiệm được thực hiện tuần tự qua 4 cấu hình trên toàn bộ tập dữ liệu mô phỏng (không loại trừ ảnh, lấy ngẫu nhiên theo seed mặc định) để đánh giá tác động của từng yếu tố lên tập `test_real`:

- **Lượt 1 (`thu1`)**: Giả thuyết rằng bổ sung 200 ảnh mô phỏng vào 30 ảnh thật (`real: 1`, `synth.count: 200`) sẽ giúp mô hình học thêm đa dạng góc nhìn và hình dáng của `car` và `person`. Kết quả AP50 thật tăng vọt từ 43.4 lên 53.2 (`car` đạt 72.1, `person` đạt 34.4). Quyết định thử giảm số lượng ảnh synthetic ở lượt kế tiếp để kiểm tra ngưỡng dữ liệu tối ưu.
- **Lượt 2 (`thu2`)**: Giả thuyết rằng giảm `synth.count` từ 200 xuống 100 ảnh mô phỏng sẽ hạn chế sự thiên lệch sang miền giả lập. Tuy nhiên, AP50 thật giảm xuống còn 45.2 (vẫn cao hơn baseline `real_only` 1.8 điểm nhưng thấp hơn `thu1`), cho thấy 100 ảnh mô phỏng chưa đủ đa dạng để bù đắp cho tập `real_train` nhỏ. Giữ mức 100 ảnh synthetic làm nền đối chứng để đo riêng tác động của augmentation ở các lượt sau.
- **Lượt 3 (`thu3`)**: Giả thuyết rằng bật augmentation đơn giản lúc train với lật ngang và biến đổi độ sáng (`fliplr: 0.5`, `hsv_v: 0.3`) sẽ tăng khả năng thích nghi ánh sáng. Kết quả AP50 thật giảm nhẹ xuống 42.5 (đặc biệt lớp `person` giảm từ 27.0 xuống 19.1) do thay đổi độ sáng `hsv_v` làm mờ đặc trưng của người đi bộ kích thước nhỏ, dù kiểm tra `results/thu3_batch.jpg` cho thấy khung nhãn sau khi lật vẫn ôm khít vật thể. Quyết định bỏ `hsv_v` ở lượt tiếp theo.
- **Lượt 4 (`thu4`)**: Giả thuyết rằng áp dụng augmentation nâng cao bằng biến đổi phong cách màu `style: "fda"` (`offline.copies: 1`, `apply_to: "synth"`, tạo thêm 100 ảnh biến đổi) kết hợp `fliplr: 0.5` sẽ đồng bộ phân bố màu sắc của ảnh CARLA về gần ảnh thật hơn. Kết quả AP50 thật tăng trở lại đạt 49.7 (cao hơn `thu2` 4.5 điểm và `real_only` 6.3 điểm). Quan sát cặp ảnh gốc và biến đổi trong `results/thu4_augmented.jpg` cùng `results/thu4_batch.jpg` cho thấy tông màu ảnh mô phỏng tự nhiên và gần với ảnh đường phố thật hơn, khung nhãn giữ nguyên độ chính xác và số khung đỏ bỏ sót trên `results/thu4_misses.jpg` giảm đáng kể so với baseline.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 43.4 | 61.1 | 25.6 | 52.3 | 70.8 | 87.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 27.2 | 38.0 | 16.4 | 24.6 | 76.2 | 95.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.2 | 72.1 | 34.4 | 54.6 | 72.4 | 100.0 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 49.7 | 67.2 | 32.2 | 52.3 | 73.1 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 45.2 | 63.4 | 27.0 | 50.8 | 72.5 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 42.5 | 66.0 | 19.1 | 50.8 | 69.5 | 99.8 |

Dựa trên chỉ số AP50 đánh giá trên 24 ảnh thật, cấu hình được chọn là `thu1` (`real: 1`, `synth.count: 200`), đạt AP50 thật bằng 53.2, cao hơn **9.8 điểm** so với baseline `real_only` (43.4). Việc bổ sung lượng ảnh mô phỏng đủ lớn (200 ảnh) giúp cải thiện đồng đều khả năng phát hiện cho cả lớp `car` (+11.0 điểm) lẫn lớp `person` (+8.8 điểm) khi dữ liệu thật còn hạn chế, đồng thời biến đổi phong cách màu FDA (`thu4`) cũng chứng minh hiệu quả rõ rệt trong việc thu hẹp khoảng cách miền dữ liệu. Tuy nhiên, một giới hạn lớn của quy trình này là việc chọn cấu hình tối ưu đều dựa trên cùng một tập `test_real` chỉ gồm 24 ảnh, dễ dẫn đến hiện tượng quá khớp (overfitting) vào tập kiểm thử nhỏ này và chưa phản ánh đầy đủ độ ổn định của mô hình trên dữ liệu thực tế đa dạng ngoài thực địa.