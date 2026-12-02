# Model Weights

Các tệp trọng số (>50 MB) không được commit trực tiếp vào Git theo quy định nộp bài:

- **LocateAnything-3B (nguồn Moon-ViT & teacher):** `https://huggingface.co/nvidia/LocateAnything-3B`
- **Normal MoonViT-SO-400M (baseline backbone):** `https://huggingface.co/moonshotai/MoonViT-SO-400M`
- **Kaggle Notebook & Checkpoint `LocateAnything-Vision` (20 MB head):** `https://www.kaggle.com/code/tommydatlc/locateanything-vs-yolo-on-pascal-voc-2007` (tải `locateanything_vision_la_voc2007.pt` từ Output đặt vào `models/`).
- **Ngưỡng confidence mặc định:** xem `models/conf.txt` (`0.35`).
