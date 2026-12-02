# LocateAnything-Vision — App Đếm & Cảnh Báo Đối Tượng 2D (Cắt Bỏ LLM)

## 1. Ý tưởng

Ứng dụng nhận diện, đếm số lượng đối tượng theo từng class (`person`, `bus`, `car`, 20 class VOC hoặc truy vấn tự do), đo tỷ lệ diện tích khung hình bị che phủ và phát cảnh báo đông đúc/quá tải (`Crowding Alert`) khi số lượng vượt ngưỡng cấu hình (`models/conf.txt`, `alert_threshold`). Bài toán hướng tới giám sát camera giao thông và khu vực công cộng, nơi mô hình YOLO gọn nhẹ (`~30 ms`) đôi khi bỏ sót chi tiết nhỏ hoặc bị khóa cứng 80 class, trong khi VLM gốc `LocateAnything-3B` lại quá nặng (`~1s/ảnh`, `9.48 GB` VRAM). Mục tiêu đề ra trên tập test giữ riêng: đạt `F1@0.5 >= 0.70` ở mức ngưỡng chọn trước, đồng thời giảm VRAM xuống dưới `1.2 GB` và độ trễ dưới `100 ms` bằng kiến trúc `LocateAnything-Vision` (cắt bỏ LLM `Qwen2.5-3B`).

## 2. Dữ liệu (data card)

Toàn bộ dữ liệu benchmark sử dụng nguồn công khai, khai báo minh bạch phần tải về và cách tách tập để tránh rò rỉ:

- **Nguồn chính — PASCAL VOC 2007** (tải từ Kaggle [`zaraks/pascal-voc-2007`](https://www.kaggle.com/datasets/zaraks/pascal-voc-2007), license công khai phục vụ nghiên cứu học thuật):
  - Tập `trainval`: `5,011` ảnh có sẵn nhãn XML chuẩn (bỏ nhãn `difficult=1`), trích `1,000`–`1,500` ảnh đầu làm tập huấn luyện Stage-1 cho Detection Head; không trộn ảnh từ tập `test`.
  - Tập `test` giữ riêng: lấy mẫu phân tầng `100` ảnh từ `4,952` ảnh `VOCtest_06-Nov-2007` (seed `42`, bảo đảm phủ đủ cả `20` class VOC, tổng `253` bounding boxes thực tế). Tập `test` và `trainval` thuộc hai split gốc độc lập của PASCAL VOC nên không trùng nguồn ảnh.
- **Nguồn phụ kiểm tra nhanh — COCO128** (`128` ảnh, `929` instances across 80 COCO classes, tải qua Ultralytics `coco128.yaml`, dùng để đo baseline `YOLOv8` / `YOLO26`).
- **Quyền riêng tư:** Dữ liệu học thuật công khai chuẩn hóa, không thu thập quay chụp cá nhân mới nên không phát sinh rủi ro danh tính riêng tư mới.

## 3. Model và train

Bài toán giải quyết đồng thời hai hướng tiếp cận và triển khai thiết kế [docs/design.md](docs/design.md):

1. **Baselines closed-set (`YOLOv8n`, `YOLOv8s`, `YOLO26n`, `YOLO26s`):** Pretrained COCO 80 class (`imgsz=640`, FP16), ánh xạ `COCO_TO_VOC` cho 20 class VOC để đo công bằng trên cùng tập test.
2. **Baseline VLM (`nvidia/LocateAnything-3B`):** Moon-ViT (`416.87M`) + MLP + `Qwen2.5-3B`, chạy chế độ `hybrid` với patch maskless SDPA tránh lỗi OOM do dense attention mask.
3. **Kiến trúc đề xuất `LocateAnything-Vision` ([src/locateanything_vision.py](src/locateanything_vision.py)):** Cắt bỏ hoàn toàn `Qwen2.5-3B`, text tokenizer và `mlp1`, chỉ giữ lại backbone `Moon-ViT` (`416.87M`), ghép `LayerNorm + Visual Projection (4608 -> 256) + Sinusoidal2DPosEmb`, Class Conditioning (`Mode A: Visual Exemplar` có cache prototype và `Mode B: Class ID Bank`) và `TransformerDecoder` 3 tầng (`5.17M` tham số) xuất song song `100` box + cosine matching score trong 1 bước `O(1)`.
4. **Log huấn luyện:**
   - Thử nghiệm Stage-1 trên RTX 3090 (80 bước AdamW, `lr=5e-4`, Hungarian Matcher + Focal/L1/GIoU loss, `51.42s`) được lưu tại [docs/train-log.csv](docs/train-log.csv): `total_loss` giảm từ `3.6641` xuống `1.3003`, `l1_loss` từ `0.1685` xuống `0.0186`, `giou_loss` từ `0.9142` xuống `0.2851`.
   - Huấn luyện mở rộng trên Kaggle Tesla T4 (80 epochs, `1,500` ảnh VOC2007 trainval, `float32` cho backbone để khắc phục tràn số `fp16`) được chạy ở [notebooks/voc_benchmark.ipynb](notebooks/voc_benchmark.ipynb).

## 4. Đo trung thực

Kết quả test: F1@0.5 (YOLO26s trên VOC2007) = 0.7440

Toàn bộ log số liệu đo thực tế được lưu tại [docs/test-metrics.txt](docs/test-metrics.txt) (ngưỡng đánh giá `conf = 0.25` cho YOLO, `0.35` trong `models/conf.txt` cho `LocateAnything-Vision`, IoU matching `0.50`).

### Bảng đối chiếu trên 100 ảnh test phân tầng PASCAL VOC 2007 (`253` boxes, Kaggle Tesla T4)

| Model | Mean Latency (ms) | `p50` (ms) | FPS | Peak VRAM (MB) | Precision | Recall | `F1@0.5` | Mean TP IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n.pt` | 97.67 | 70.05 | 10.24 | 41.5 | 0.6314 | 0.8261 | 0.7158 | 0.8802 |
| `yolov8s.pt` | 35.83 | 13.59 | 27.91 | 49.1 | 0.6162 | 0.9012 | 0.7319 | 0.8883 |
| `yolo26n.pt` | 36.25 | 18.10 | 27.59 | 60.5 | 0.6443 | 0.8735 | 0.7416 | 0.8796 |
| `yolo26s.pt` | 36.99 | 18.05 | 27.04 | 117.0 | 0.6223 | **0.9249** | **0.7440** | 0.8936 |
| `LocateAnything-3B (hybrid)` | 3934.24 | 3655.28 | 0.25 | 7896.9 | 0.4329 | 0.9051 | 0.5857 | **0.8961** |
| `LocateAnything-Vision` (v2 `fp16` 20ep) | 151.58 | 151.83 | 6.60 | 1101.9 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `LocateAnything-Vision` (v3 `fp32` 80ep: LA vs Normal MoonViT) | *Đang chạy Kaggle v3* | — | — | — | *Sẽ cập nhật sau khi Kaggle v3 hoàn tất* | — | — | — |

### Phân tích 3 lỗi thực tế quan sát được

1. **Lỗi 1 — Sót vật thể nhỏ / che khuất trên `zidane.jpg` (Recall):** Toàn bộ 4 biến thể `YOLOv8n/s` và `YOLO26n/s` chỉ phát hiện `3` đối tượng (`2 person`, `1 tie`), bỏ sót chiếc cà vạt thứ hai bên phải; trong khi `LocateAnything-3B` bắt đủ `4/4` (`2 person`, `2 tie`).

![Error 1 zidane](docs/error-1-zidane.png)

2. **Lỗi 2 — Báo nhầm trên `bus.jpg` (False Positive):** `YOLOv8n` nhận diện thừa `1 stop sign` (`6` detections thay vì `5`), làm giảm Precision (`0.6314` trên VOC2007), trong khi `LocateAnything-3B`, `YOLOv8s` và `YOLO26` cho đúng `4 person + 1 bus`.

![Error 2 bus](docs/error-2-bus.png)

3. **Lỗi 3 — Tràn số `fp16` trên Tesla T4 & giảm Precision của VLM khi prompt 20 class cùng lúc:**
   - Ở Kaggle v2 (`LocateAnything-Vision` chạy `torch.float16` trên T4), activation của `MoonViT` (vốn pretrain ở `bfloat16`) vượt ngưỡng `65,504` của `fp16`, khiến loss ngay Epoch 1 vọt lên `8,063,741,462.8` và cho ra `109 FP / 0 TP` (`F1 = 0.0000`). Bản v3 đã sửa bằng `float32` + `LayerNorm(vit_dim)`.
   - Khi prompt cả `20` class VOC đồng thời cho `LocateAnything-3B`, mô hình sinh tới `300` false positives trên `100` ảnh (nhận diện thêm chi tiết không nằm trong ground-truth VOC), kéo Precision xuống `0.4329` dù Recall đạt `0.9051` và `mean_tp_iou` cao nhất (`0.8961`).

![Error 3 vlm and fp16](docs/error-3-vlm-and-fp16.png)

## 5. App

Demo: docs/demo/app-demo.png

- **Chức năng xử lý ngoài vẽ box ([src/app.py](src/app.py)):**
  - Tự động **đếm số lượng từng class** (`counts_by_class` qua `compute_scene_decisions`).
  - **Đo tỷ lệ diện tích khung hình bị che phủ** (`coverage_pct`).
  - **Cảnh báo vượt ngưỡng đông đúc** (`alert_triggered`: so sánh số lượng class mục tiêu với `alert_threshold`, đổi banner sang đỏ `"ALERT: Threshold reached"` và xuất JSON chi tiết).
- **Demo trực quan & Slide thuyết trình:**
  - Ảnh màn hình đầu ra app đếm + cảnh báo: [docs/demo/app-demo.png](docs/demo/app-demo.png)
  - Slide thuyết trình tương tác (GitHub Pages): https://nguyenducdat298.github.io/ (mã nguồn tại [docs/slides/index.html](docs/slides/index.html) và kịch bản [docs/slides/script.md](docs/slides/script.md))
  - Notebook Kaggle công khai để upload ảnh test trực tiếp (Cell 5): https://www.kaggle.com/code/tommydatlc/locateanything-vs-yolo-on-pascal-voc-2007

## 6. Thử nghiệm thêm (tuỳ chọn)

Thực hiện thí nghiệm đối chứng kiến trúc trên cùng RTX 3090 (đo bằng [src/benchmark_design.py](src/benchmark_design.py) và [src/benchmark_yolo_vs_locateanything.py](src/benchmark_yolo_vs_locateanything.py)) để kiểm chứng tác động của việc cắt LLM `Qwen2.5-3B`:

| Cấu hình | Tham số | GPU Mean (ms) | E2E Mean (ms) | Peak VRAM (MB) | Ghi chú |
|---|---|---:|---:|---:|---|
| `LocateAnything-3B (hybrid, short<=1024)` | ~3,600M | — | 984.15 | 9,712.6 | Patch maskless SDPA |
| `LocateAnything-Vision (644x644, Mode B)` | 422.04M | 139.67 | 168.03 | 997.7 | Giảm 9.7× VRAM |
| `LocateAnything-Vision (644x644, Mode A cached)` | 422.04M | 100.00 | 142.94 | 997.7 | Cache prototype 1 lần |
| `LocateAnything-Vision (644x644, Mode A uncached)` | 422.04M | 297.89 | 330.72 | 997.9 | Chạy ViT cho cả ảnh mẫu |
| `LocateAnything-Vision (532x532, Mode B)` | 422.04M | **66.51** | **96.89** | **971.6** | `52.50 ms` p50 (~15 FPS) |

Thí nghiệm đối chứng giữa **LA-MoonViT** (trích từ `LocateAnything-3B`) và **Normal `moonshotai/MoonViT-SO-400M`** trên Kaggle v3 (80 epochs, `fp32`) được tích hợp sẵn trong [notebooks/voc_benchmark.ipynb](notebooks/voc_benchmark.ipynb) để bổ sung số liệu ngay khi job Kaggle hoàn tất.

## 7. Hạn chế và bước tiếp

1. **Hạn chế vật thể nhỏ và cảnh dày đặc:** `Moon-ViT` xuất đặc trưng đơn tỷ lệ (stride `28` sau `patch_size=14` và `2×2` merge) với `100` object queries nên sẽ yếu hơn các đầu dò đa tỷ lệ P3/P4/P5 của `YOLOv8`/`YOLO26` khi vật thể quá nhỏ hoặc vượt quá `100` đối tượng/ảnh.
2. **Độ trễ trên GPU đời cũ / `fp16`:** Trên Tesla T4 (`sm_75`), việc phải chạy `Moon-ViT` ở `fp32` làm chậm tốc độ hơn so với Ampere (`bfloat16` trên RTX 3090).
3. **Bước tiếp theo:** Cập nhật bảng điểm 80-epoch `LA-MoonViT` vs `Normal MoonViT` từ Kaggle v3, bổ sung `SimpleFPN` + tăng lên `300` queries, thực hiện Stage-2 mở khóa nhẹ các tầng cuối `Moon-ViT` (`lr=1e-5`), và thử xuất ONNX/TensorRT cho `LocateAnything-Vision`.

## 8. Cách chạy lại

```bash
# 1. Cài đặt phụ thuộc từ gốc repo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Kiểm tra định dạng nộp bài & unit test
python3 verify.py
python3 -m unittest discover -s tests

# 3. Chạy app đếm & cảnh báo (Gradio UI)
MODEL_PATH=nvidia/LocateAnything-3B PORT=7860 python3 src/app.py

# 4. Chạy benchmark LocateAnything-Vision (Stage-1 + tốc độ/VRAM)
# Đặt trọng số nvidia/LocateAnything-3B tại models/LocateAnything-3B hoặc dùng Kaggle notebook:
# notebooks/voc_benchmark.ipynb
python3 src/benchmark_design.py
```
