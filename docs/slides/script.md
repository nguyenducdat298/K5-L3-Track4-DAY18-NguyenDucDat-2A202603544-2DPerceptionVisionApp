# Từ YOLO Đến LocateAnything-Vision — Cắt Bỏ LLM Để Nhanh Và Chính Xác

## TỔNG QUAN
- **Chủ đề:** YOLO nhanh nhưng độ chính xác chưa cao → chuyển sang LocateAnything-3B → LocateAnything quá nặng → cắt bỏ phần LLM (`Qwen2.5-3B`) để tạo `LocateAnything-Vision` → benchmark đối chiếu.
- **Đối tượng khán giả:** Kỹ sư AI / Computer Vision và học viên AI20k Track 4.
- **Tổng thời lượng dự kiến:** ~4 phút · ~570 từ · 10 slides.
- **Tone:** Thẳng thắn, đảo ngược kỳ vọng, thực chiến kỹ thuật.
- **Style mặc định:** Nền trắng, chữ đen, font `Bahnschrift` (đỏ/tối + gạch bỏ cho phủ định; xanh lá cho giải pháp).

---

### Slide 1 — Hook (~15s)
- **Bố cục:** Câu khẳng định
- **Màu sắc:** Trắng mặc định
- **Hiển thị trên slide:** `YOLO chạy 30 mili-giây. Vậy bài toán kết thúc rồi chứ?`
- **Lời nói:**

  Đa số dự án Computer Vision đều bắt đầu bằng YOLO vì nó chạy chỉ mất 30 mili-giây một khung hình.

  Nghe qua thì tưởng bài toán nhận diện thế là xong rồi.

---

### Slide 2 — Vấn đề 1: YOLO nhanh nhưng chưa đủ chính xác (~20s)
- **Bố cục:** Câu khẳng định
- **Màu sắc:** Đỏ + gạch bỏ
- **Hiển thị trên slide:** `~~Nhanh là đủ dùng~~` · `YOLOv8n mAP@0.5 trên COCO128 chỉ 0.610 · Sót vật thể nhỏ · Khóa cứng 80 class`
- **Lời nói:**

  **[Chuyển Slide — Nền đỏ, gạch bỏ chữ]**

  Thế nhưng khi đưa vào cảnh thật, cái giá của việc quá nhẹ bắt đầu lộ ra.

  Trên COCO128, YOLOv8n chỉ đạt mAP@0.5 là 0.610 — dễ sót vật thể nhỏ, đôi lúc báo nhầm, và bị khóa cứng trong 80 class cố định.

---

### Slide 3 — Chuyển sang LocateAnything-3B (~25s)
- **Bố cục:** Tiêu đề + 2 Hình ảnh
- **Màu sắc:** Trắng mặc định
- **Hiển thị trên slide:**
  - **Tiêu đề:** `**Thế nên ta chuyển sang LocateAnything-3B để nhìn chính xác hơn**`
  - **Visual & Caption:**
    1. `[Hình 1: ảnh zidane.jpg]` — *Caption:* `LocateAnything bắt đủ 2 cà vạt — YOLO chỉ thấy 1`
    2. `[Hình 2: ảnh bus.jpg]` — *Caption:* `YOLOv8n báo nhầm stop sign — LocateAnything chuẩn 5/5`
- **Lời nói:**

  **[Chỉ Hình 1: zidane.jpg]**

  Thế nên ta chuyển sang LocateAnything-3B — và ngay lập tức con mắt nó tinh hơn hẳn: ở ảnh Zidane, nó bắt trọn cả 2 chiếc cà vạt trong khi toàn bộ 4 bản YOLO đều sót mất một chiếc.

  **[Click — Chỉ Hình 2: bus.jpg]**

  Ở ảnh xe buýt, nó bắt chuẩn xác 5/5 mục tiêu mà không dính báo nhầm như YOLOv8n.

---

### Slide 4 — Vấn đề 2: LocateAnything quá nặng (~20s)
- **Bố cục:** Câu khẳng định
- **Màu sắc:** Đỏ
- **Hiển thị trên slide:** `Nhưng LocateAnything-3B quá nặng` · `3.6 tỷ tham số · 9.48 GB VRAM · ~1 giây/ảnh · OOM ngay khi GPU bận`
- **Lời nói:**

  **[Chuyển Slide — Nền đỏ]**

  Tuy nhiên, vừa giải quyết được độ chính xác thì lại đụng ngay bức tường khác: nó quá nặng.

  3.6 tỷ tham số, ngốn 9.48 GB VRAM, mất gần 1 giây cho một tấm ảnh trên RTX 3090 — và văng lỗi hết bộ nhớ ngay khi GPU đang chạy thêm việc khác.

---

### Slide 5 — Thủ phạm thật sự: Nhánh LLM (~15s)
- **Bố cục:** Câu khẳng định
- **Màu sắc:** Nền tối
- **Hiển thị trên slide:** `Không cần hỏi đáp tự do. Vậy tại sao phải cõng Qwen2.5-3B?`
- **Lời nói:**

  **[Chuyển Slide — Nền tối]**

  Nhưng nếu nhìn kỹ vào bên trong LocateAnything-3B, ta không hề cần nó trò chuyện hay viết văn bản tự do.

  Thứ chiếm tới gần 90% kích thước và độ trễ lại chính là khối LLM Qwen2.5-3B.

---

### Slide 6 — Motion Graphics: Cắt LLM (~35s)
- **Bố cục:** Motion Graphics (không tiêu đề, không caption)
- **Màu sắc:** Trắng mặc định (`Bahnschrift`, `easeInOutExpo`)
- **Lời nói:**

  **[Anim Bước 1–2: Gạch bỏ Qwen2.5-3B LLM]**

  Vậy giải pháp rất thẳng thắn: cắt bỏ hoàn toàn Qwen2.5-3B và tokenizer.

  **[Anim Bước 3–4: Nối Moon-ViT + Class Input → Vision Decoder → 100 Boxes]**

  Ta giữ nguyên con mắt Moon-ViT 417 triệu tham số đã được pretrain trên 785 triệu box, thay phần nhập chữ bằng ảnh mẫu hoặc Class ID, rồi gắn thêm một Vision Decoder chỉ 5.17 triệu tham số để dự đoán song song 100 box trong đúng 1 bước O(1).

---

### Slide 7 — Chốt giải pháp (~15s)
- **Bố cục:** Câu khẳng định
- **Màu sắc:** Xanh lá
- **Hiển thị trên slide:** `Cắt bỏ phần LLM. Giữ nguyên con mắt Moon-ViT. Detect song song 1 bước O(1).`
- **Lời nói:**

  **[Chuyển Slide — Nền xanh]**

  Giữ lại đúng bộ não thị giác đắt giá nhất, cắt sạch phần ngôn ngữ dư thừa — tổng kích thước tụt xuống còn 422 triệu tham số.

---

### Slide 8 — Benchmark RTX 3090 (~25s)
- **Bố cục:** Tiêu đề + 2 Biểu đồ
- **Màu sắc:** Trắng mặc định
- **Hiển thị trên slide:**
  - **Tiêu đề:** `**Kết quả cắt LLM trên RTX 3090: VRAM giảm 9.7×, nhanh hơn 10–15×**`
  - **Visual & Caption:**
    1. `[Hình 1: Biểu đồ Latency]` — *Caption:* `Nhanh hơn bản gốc 10–15 lần`
    2. `[Hình 2: Biểu đồ Peak VRAM]` — *Caption:* `Dưới 1 GB VRAM thay vì gần 10 GB`
- **Lời nói:**

  **[Chỉ Hình 1: Biểu đồ Latency]**

  Kết quả đo thực tế trên RTX 3090: độ trễ giảm từ 984 mili-giây xuống còn 66.5 mili-giây ở cấu hình 532px.

  **[Click — Chỉ Hình 2: Biểu đồ VRAM]**

  Và VRAM đỉnh tụt từ 9.7 GB xuống dưới 1 GB — nhẹ hơn gần 10 lần.

---

### Slide 9 — Benchmark độc lập PASCAL VOC 2007 (~30s)
- **Bố cục:** Tiêu đề + Bảng số liệu
- **Màu sắc:** Trắng mặc định
- **Hiển thị trên slide:** `**Kiểm chứng chéo trên PASCAL VOC 2007 (Kaggle T4)**` *(cập nhật từ Kaggle output)*.

---

### Slide 10 — Kết luận (~15s)
- **Bố cục:** Câu khẳng định
- **Màu sắc:** Xanh lá
- **Hiển thị trên slide:** `Muốn nhẹ & biên nhỏ → YOLO. Muốn mắt tinh của LocateAnything mà không cõng LLM → LocateAnything-Vision.`
- **Lời nói:**

  **[Chuyển Slide — Nền xanh]**

  Cần tối đa tốc độ trên thiết bị biên hãy chọn YOLO — còn muốn tận dụng đôi mắt của LocateAnything với mức VRAM dưới 1 GB, hãy cắt LLM sang LocateAnything-Vision.

---

## 4 CÂU HỎI CHO KHÁN GIẢ
1. Vì sao YOLO nhanh ~30ms nhưng vẫn cần đến những mô hình như LocateAnything trong các bài toán thực tế?
2. Khi cắt bỏ `Qwen2.5-3B` khỏi LocateAnything-3B, hai thành phần nào được dùng để thay thế việc hiểu prompt văn bản và giải mã bounding box?
3. Trên RTX 3090, việc cắt LLM giúp giảm bao nhiêu lần VRAM và tốc độ cải thiện ra sao so với LocateAnything-3B gốc?
4. Giữa MoonViT lấy từ LocateAnything-3B và MoonViT-SO-400M gốc, bạn kỳ vọng bản nào hội tụ tốt hơn khi chỉ train nhẹ phần Detection Head?
