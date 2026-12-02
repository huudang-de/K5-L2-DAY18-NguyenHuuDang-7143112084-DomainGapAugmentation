# Báo cáo Day 18

Mã số: 7143112084
Link fork GitHub: https://github.com/huudang-de/K5-L2-DAY18-NguyenHuuDang-7143112084-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (CPU)

## 1. Dữ liệu và rà nhãn

Kết quả chạy lệnh `scripts/lab.py labels` trên hai tập ảnh thật sau khi rà nhãn thủ công:
- Tập `test_real` (24 ảnh): tổng cộng 110 `car` và 22 `person`; so với nhãn gán sẵn của YOLO26x: **giữ nguyên 130, chỉnh 1, thêm 1, xóa 12**.
- Tập `real_train` (30 ảnh): tổng cộng 135 `car` và 13 `person`; so với nhãn gán sẵn: **giữ nguyên 145, chỉnh 1, thêm 2, xóa 31**.

Lỗi gán nhãn phổ biến nhất của YOLO26x là gán thừa các vật thể quá nhỏ ở rất xa (nhỏ hơn khoảng 12×12 pixel), gán nhầm người đang đi xe đạp/xe máy hoặc các đối tượng không thuộc quy tắc nhãn (nên phải xóa 12 box ở tập test và 31 box ở tập train), đồng thời bỏ sót một số vật thể bị che khuất một phần. Một trường hợp khó quyết định là các xe đậu san sát hoặc bị che khuất phần lớn ở phía xa trên ảnh `r028.jpg` và `r020.jpg` (cũng như phân biệt ngưỡng kích thước 12×12 pixel với các xe ở cuối đường trên ảnh `r059.jpg`), cần phóng to để kiểm tra phần nhìn thấy và giữ đúng quy tắc loại bỏ vật quá nhỏ.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 67.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 41.4 | 60.5 | 22.3 | 83.9 |
| synth_only | 32.2 | 45.2 | 19.2 | 99.8 |

Khi chỉ train trên ảnh mô phỏng (`synth_only`), model đạt 99.8 AP50 trên tập `test_synth` nhưng tụt xuống chỉ còn 32.2 AP50 trên ảnh thật, tạo ra domain gap lên tới 67.6 điểm AP50. Quan sát `results/synth_only_misses.jpg`, trên ảnh `r028.jpg` model chỉ phát hiện được phần đầu chiếc xe bán tải trắng lớn ở gần (khung xanh) nhưng bỏ sót hàng loạt xe đậu trong bóng râm và người đi bộ ở phía xa (khung đỏ); tương tự trên ảnh `r020.jpg`, nhiều xe đậu dọc hai bên đường ở cự ly trung bình–xa bị bỏ sót hoàn toàn. Nguyên nhân chính là sự khác biệt rõ rệt về phân bố ánh sáng, độ tương phản vùng tối/bóng râm và mật độ xe đậu san sát bị che khuất nhiều lớp trên đường phố thật so với môi trường giả lập CARLA sạch và ít che khuất hơn.

## 3. Quá trình thử nghiệm

Các thử nghiệm đều giữ `iterations: 400`, `imgsz: 480`, `freeze: 10`, `real: 1` (30 ảnh thật) và lấy ảnh mô phỏng từ tập `synth` (không lọc `synth_exclude`, thay đổi từng yếu tố một):

1. **`thu1` (30 thật + 200 synth, không aug):**
   - *Giả thuyết:* Thêm 200 ảnh mô phỏng giúp tăng số lượng mẫu và cải thiện AP50 trên ảnh thật so với `real_only`.
   - *Kết quả:* AP50 thật tăng từ 41.4 lên **44.5** (`car` 64.2, `person` 24.8), AP50 synth đạt 99.8.
   - *Quyết định:* Lượng synth 200 gấp gần 7 lần ảnh thật có thể làm loãng đặc trưng ảnh thật, nên thử giảm `synth.count` xuống 100 ở lượt sau.

2. **`thu2` (30 thật + 100 synth, không aug):**
   - *Giả thuyết:* Giảm số ảnh mô phỏng từ 200 xuống 100 sẽ cân bằng tốt hơn với 30 ảnh thật và giảm nhiễu domain gap.
   - *Kết quả:* AP50 thật tăng tiếp lên **47.2** (`car` 62.0, `person` 32.5, đặc biệt `person` tăng +7.7 điểm so với `thu1`), Recall đạt 56.1.
   - *Quyết định:* Giữ mốc `synth.count: 100` và thử thêm augmentation đơn giản ở `thu3`.

3. **`thu3` (30 thật + 100 synth + aug đơn giản `fliplr: 0.5`, `hsv_v: 0.3`, `scale: 0.3`):**
   - *Giả thuyết:* Lật ngang, thay đổi độ sáng và thu phóng nhẹ giúp tăng đa dạng góc nhìn và kích thước vật thể mà không làm méo cấu trúc ảnh thật.
   - *Kết quả:* AP50 thật tăng mạnh lên **54.2** (`car` 67.9, `person` 40.4, Precision 75.3, AP50 synth 100.0). Quan sát `results/thu3_batch.jpg` cho thấy các ảnh thật (`r059.jpg`, `r046.jpg`) và ảnh synth (`train-s-03-0009.jpg`, `val-s-02-0004.jpg`) sau khi biến đổi độ sáng/thu phóng vẫn giữ hình dáng vật thể rõ nét và bounding box bám sát chính xác.
   - *Quyết định:* Tiếp tục thử augmentation nâng cao ở `thu4` để kiểm tra xem chuyển phong cách và dán thêm người có cải thiện thêm không.

4. **`thu4` (30 thật + 100 synth + `fliplr: 0.5`, `mosaic: 0.5`, `offline`: `copies: 1`, `apply_to: "synth"`, `style: "fda"`, `paste_person: 2`):**
   - *Giả thuyết:* Dùng `fda` mượn phổ màu từ ảnh thật kết hợp dán thêm `person` cỡ nhỏ và `mosaic` sẽ thu hẹp domain gap và cải thiện lớp `person`.
   - *Kết quả:* AP50 thật đạt **48.1** (`car` 65.8, `person` 30.5), cao hơn `thu2` (47.2) nhưng thấp hơn `thu3` (54.2). Soi `results/thu4_augmented.jpg` thấy phép `fda` tạo ra các quầng loang sáng trắng/xanh/tím bất thường trên mặt đường và bầu trời ở ảnh sương mù/ban đêm, đồng thời một số `person` dán thêm đôi khi đè lên thân xe buýt, làm tăng nhiễu so với augmentation đơn giản ở `thu3`.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 41.4 | 60.5 | 22.3 | 54.5 | 70.6 | 83.9 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.2 | 45.2 | 19.2 | 28.8 | 92.7 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 54.2 | 67.9 | 40.4 | 55.3 | 75.3 | 100.0 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 48.1 | 65.8 | 30.5 | 50.8 | 75.3 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 47.2 | 62.0 | 32.5 | 56.1 | 71.2 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 44.5 | 64.2 | 24.8 | 52.3 | 73.4 | 99.8 |

Cấu hình được chọn là **`thu3`** (`real: 1`, `synth.count: 100`, `augment: {fliplr: 0.5, hsv_v: 0.3, scale: 0.3}`) với AP50 trên 24 ảnh thật đạt **54.2**, cải thiện **+12.8 điểm AP50** so với baseline `real_only` (41.4), trong đó cả hai lớp đều tăng rõ rệt (`car`: 60.5 → 67.9, `person`: 22.3 → 40.4). Giới hạn của kết quả này là toàn bộ quá trình so sánh và chọn cấu hình đều dựa trên cùng một tập 24 ảnh `test_real` (chỉ có 22 nhãn `person`), nên chênh lệch vài điểm AP50 có thể chịu ảnh hưởng của việc tối ưu quá khớp lên tập kiểm thử nhỏ này và chưa chắc phản ánh chính xác mức cải thiện trên tập ảnh chấm riêng có phân bố bối cảnh khác.
