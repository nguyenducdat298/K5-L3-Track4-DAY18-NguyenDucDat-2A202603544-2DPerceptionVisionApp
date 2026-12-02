# Thiết kế Kiến trúc: Vision-Only Class-Conditioned Detector (Tách từ LocateAnything)

Tài liệu này mô tả thiết kế hệ thống **bỏ hoàn toàn nhánh Text và LLM (`Qwen2.5`)** khỏi mô hình **LocateAnything**, thay bằng một **Detection Head thuần Vision** chạy song song trong 1 bước duy nhất, đồng thời bổ sung **1 đầu vào riêng biệt để chỉ định class cần phân biệt** (không dùng văn bản).

---

## 1. Động lực & Vấn đề cần giải quyết

Trong bài báo **LocateAnything** (`arXiv:2605.27365`), mô hình gốc gồm:
$$\text{Image} \xrightarrow{\text{Moon-ViT}} \text{Visual Tokens} \xrightarrow{\text{2-layer MLP}} \text{Qwen2.5 (3B)} \xrightarrow{\text{PBD (MTP/Hybrid)}} \text{Semantic + Box Blocks}$$

Dù **Parallel Box Decoding (PBD)** giúp tăng tốc lên `12.7 – 15.3 BPS` (nhanh hơn >10× so với VLM sinh chữ số), kiến trúc gốc vẫn gặp 3 hạn chế nếu bài toán thực tế **chỉ cần detect một vài class nhất định**:
1. **Dư thừa năng lực ngôn ngữ**: LLM 3B tham số chiếm phần lớn bộ nhớ và thời gian tính toán, dù không cần hiểu câu hỏi tự do hay sinh text.
2. **Độ trễ phụ thuộc vào số lượng vật thể ($O(N_{\text{box}})$)**: Dù mỗi box được giải mã trong 1 bước block, hệ thống vẫn phải lặp qua nhiều bước (Semantic Block + Box Block) khi số vật thể trong ảnh tăng lên.
3. **Cơ chế fallback phức tạp**: Hybrid Mode vẫn cần kiểm tra cú pháp và đôi lúc quay lui về Next-Token Prediction (NTP) tuần tự.

**Giải pháp (LocateAnything-Vision):**
* **Loại bỏ hoàn toàn** Text Tokenizer, Embedding văn bản, `MLP Projector` nối LLM và bộ giải mã `Qwen2.5`.
* **Giữ lại** `Moon-ViT` (hoặc tinh gọn thành backbone thuần thị giác) để tận dụng biểu diễn không gian chất lượng cao đã được pretrain.
* **Thêm 1 đầu vào chỉ định class (phi-văn-bản)** để mô hình biết đang cần phân biệt/tìm đối tượng nào.
* **Gắn Detection Head thuần Vision** (kiểu DETR/Deformable-DETR nhẹ) dự đoán toàn bộ bounding box trong **1 forward pass duy nhất ($O(1)$ theo số lượng box)**.

---

## 2. Đặc tả Input / Output

Mô hình nhận **2 đầu vào** (hoàn toàn không có text):

### Input 1: Ảnh cần nhận diện (`target_image`)
* Dạng tensor: $I \in \mathbb{R}^{B \times 3 \times H \times W}$
* Kích thước khuyến nghị khi deploy tối ưu tốc độ: cố định $(H, W) = (640, 640)$ hoặc $(518, 518)$ (thay vì native resolution động của bản gốc, giúp compile tốt sang ONNX / TensorRT).

### Input 2: Đầu vào chỉ định Class cần phân biệt (`class_prompt`)
Để thay thế hoàn toàn text prompt mà vẫn điều khiển được class cần detect, thiết kế hỗ trợ **2 chế độ đầu vào thuần phi-văn-bản** (dùng chung một chuẩn vector điều kiện $P \in \mathbb{R}^{B \times K_{\text{active}} \times D}$ bên trong mô hình):

| Chế độ Input 2 | Kiểu dữ liệu | Cách hoạt động | Phù hợp khi |
| :--- | :--- | :--- | :--- |
| **Mode A: Visual Exemplar (Ảnh mẫu)** | $I_{\text{cls}} \in \mathbb{R}^{B \times K_{\text{active}} \times 3 \times H_s \times W_s}$ (vd $128\times128$ hoặc $224\times224$) | Ảnh crop mẫu của từng class đi qua chung `Moon-ViT` (shared weights) + Attention Pooling để tạo prototype $p_c \in \mathbb{R}^D$. | Muốn **100% thuần Vision**, dễ thay đổi/thêm class mới bằng ảnh mẫu mà không cần train lại từ đầu. |
| **Mode B: Class ID / Mask** | `class_ids` $\in \{0, \dots, K-1\}^{K_{\text{active}}}$ | Tra cứu trực tiếp từ *Learnable Class Prototype Bank* $E \in \mathbb{R}^{K \times D}$ được học sẵn trong lúc train. | Tập $K$ class cố định (vd 3–20 class), cần **tốc độ tối đa** (chi phí xử lý Input 2 = 0). |

> **Mẹo tối ưu cho Mode A (Visual Exemplar) khi chạy real-time:**
> Nếu tập class cần detect ít thay đổi trong phiên chạy (ví dụ camera giám sát cố định 3 class), vector prototype $p_c$ từ ảnh mẫu $I_{\text{cls}}$ chỉ cần tính **1 lần duy nhất lúc khởi động** và **cache lại trong VRAM**. Trong các frame video tiếp theo, tốc độ suy luận của Mode A tương đương Mode B.

### Output: Dự đoán song song toàn bộ ảnh
* `pred_boxes`: $\hat{B} \in [0, 1]^{B \times N \times 4}$ — tọa độ chuẩn hóa $(c_x, c_y, w, h)$ cho $N$ object queries (ví dụ $N = 100$ hoặc $300$).
* `pred_logits`: $\hat{S} \in \mathbb{R}^{B \times N \times K_{\text{active}}}$ — điểm tin cậy khớp giữa từng box dự đoán với từng class được truyền ở Input 2.

---

## 3. Kiến trúc chi tiết

```mermaid
flowchart LR
    I["Input 1: Target Image (3xHxW)"] --> B["Vision Backbone (Moon-ViT)"]
    B --> Proj["Neck / Projection (D_v -> D=256) + 2D PosEmb"]
    Proj --> Z["Visual Tokens Z (M x D)"]

    C_A["Input 2A: Visual Exemplar (Ảnh mẫu class)"] --> B_share["Shared Moon-ViT + Attn Pool"]
    C_B["Input 2B: Class IDs"] --> E_bank["Learnable Prototype Bank"]
    B_share --> P["Class Prototypes P (K_active x D)"]
    E_bank --> P

    P --> Q_cond["Query Conditioning (Q + P)"]
    Z --> Dec["Lightweight Vision Decoder (2-4 layers, D=256)"]
    Q_cond --> Dec

    Dec --> BoxHead["Box MLP Head -> (cx, cy, w, h)"]
    Dec --> SimHead["Dot-Product / Cosine Match với P -> Class Scores"]
```

### 3.1. Vision Backbone & Neck (`Moon-ViT` + Feature Projection)
* **Backbone**: Dùng `Moon-ViT` từ trọng số pretrain của LocateAnything (hoặc trích xuất từ checkpoint gốc). Đầu ra cho chuỗi visual patch tokens $Z_v \in \mathbb{R}^{M \times D_v}$.
* **Projection (Giảm chiều ẩn)**: Thay vì chiếu lên chiều lớn của Qwen2.5 ($D_{\text{LLM}} \approx 2048$), ta chiếu xuống không gian gọn nhẹ **$D = 256$** bằng một lớp `Conv1x1` / `Linear + LayerNorm`.
* **2D Positional Encoding**: Bổ sung Sinusoidal 2D hoặc RoPE 2D để giữ tọa độ không gian chính xác.
* *(Tùy chọn cho vật thể nhỏ/dày đặc)*: Dùng **SimpleFPN** (giống ViTDet) lấy feature từ một vài tầng của ViT tạo thành 3 bản đồ đặc trưng đa tỷ lệ ($1/8, 1/16, 1/32$) giúp cải thiện phát hiện vật thể nhỏ.

### 3.2. Class Conditioning Encoder (Xử lý Input 2)
* **Với Mode A (Visual Exemplar)**:
  * Ảnh mẫu $I_{\text{cls}}$ đi qua `Moon-ViT` $\rightarrow$ thu được patch tokens $Z_s \in \mathbb{R}^{M_s \times D_v}$.
  * Dùng **Attention Pooling** (1 query vector học được cross-attend vào $Z_s$) để tổng hợp thông tin ngoại hình cốt lõi của vật thể mẫu thành vector $p_c \in \mathbb{R}^D$, loại bỏ nhiễu nền.
* **Với Mode B (Class ID)**:
  * Lấy trực tiếp $p_c = E[c] \in \mathbb{R}^D$.
* **Chuẩn hóa**: Áp dụng `L2-normalize` hoặc `LayerNorm` lên $P = [p_1, \dots, p_{K_{\text{active}}}]$.

### 3.3. Lightweight Vision Detection Head (Thay thế LLM)
Sử dụng kiến trúc **Query-based Transformer Decoder** (2 đến 4 tầng, $D = 256$, 8 attention heads):
1. **Khởi tạo Object Queries có điều kiện**:
   * Có $N$ queries nền tảng học được $Q_0 \in \mathbb{R}^{N \times D}$ (hoặc chia nhóm $N / K_{\text{active}}$ queries cho mỗi class, hoặc để toàn bộ $N$ queries cross-attend vào $P$).
   * Cộng/trộn thông tin từ $P$ vào queries (ví dụ: mỗi nhóm queries tương ứng một class $c$ được cộng trực tiếp $p_c$: $Q_{\text{cond}}^{(c)} = Q_{\text{base}} + \text{MLP}(p_c)$).
   * *Tùy chọn tăng độ bám mục tiêu*: Áp dụng **Feature Modulation** (tính cosine similarity map giữa visual tokens $Z$ và $P$ rồi nối hoặc nhân trọng số vào $Z$ trước khi vào Decoder).
2. **Decoder Layers**:
   * **Self-Attention**: Giữa $N$ queries với nhau giúp loại bỏ dự đoán trùng lặp (học cơ chế ức chế nội tại, bỏ được bước NMS khi suy luận).
   * **Cross-Attention**: Từ $Q$ vào Visual Tokens $Z$ (hoặc Multi-scale Deformable Attention để giảm độ phức tạp từ $O(NM)$ xuống $O(N \cdot K_{\text{points}})$).
3. **Prediction Heads (1 bước song song)**:
   * **Box Head**: 3-layer MLP $\rightarrow$ Sigmoid $\rightarrow$ $(c_x, c_y, w, h) \in [0, 1]^4$.
   * **Class Match Head**: Tính độ tương đồng giữa embedding đầu ra của query $h_i \in \mathbb{R}^D$ và vector prototype $p_c \in \mathbb{R}^D$:
     $$s_{i, c} = \tau \cdot \text{CosineSim}(W_q h_i, W_k p_c) + b$$
     Nhờ cơ chế matching động theo $p_c$, đầu ra thích ứng trực tiếp với class được cấp ở Input 2.

---

## 4. Chiến lược Huấn luyện

### 4.1. Ghép cặp nhãn (Bipartite Matching) & Mẫu âm tính
* Sử dụng **Hungarian Matcher** (giống DETR / DINO) để ghép 1-1 giữa $N$ dự đoán và $G$ ground-truth boxes thuộc các class đang có trong Input 2.
* **Negative Class Sampling** (kế thừa ý tưởng *Negative Block* từ LocateAnything): Trong mỗi batch, cố tình đưa thêm vào Input 2 một số class **không xuất hiện** trong ảnh target, ép mô hình gán điểm thấp cho các class đó $\rightarrow$ giảm tỷ lệ báo nhầm (false positive).

### 4.2. Hàm mất mát (Loss Function)
$$\mathcal{L}_{\text{total}} = \lambda_{\text{cls}} \mathcal{L}_{\text{Focal}}(S, Y) + \lambda_{\text{L1}} \mathcal{L}_{\text{L1}}(\hat{B}, B) + \lambda_{\text{giou}} \mathcal{L}_{\text{GIoU}}(\hat{B}, B)$$
*(Có thể bổ sung Auxiliary Loss ở từng tầng Decoder trung gian để hội tụ nhanh hơn và Knowledge Distillation Loss từ mô hình LocateAnything-3B gốc nếu thiếu dữ liệu gán nhãn).*

### 4.3. Lộ trình Fine-tuning 2 bước
1. **Stage 1 (Warm-up Head)**: Đóng băng `Moon-ViT`, chỉ train `Projection`, `Class Conditioning Encoder`, và `Detection Head` (lr = `1e-4`, AdamW). Giúp head nhanh chóng thích nghi với không gian đặc trưng có sẵn của `Moon-ViT`.
2. **Stage 2 (End-to-end Fine-tuning)**: Mở khóa các tầng cuối (hoặc toàn bộ) `Moon-ViT` với lr nhỏ (`1e-5` cho backbone, `1e-4` cho head) trên dữ liệu các class mục tiêu để tối ưu hóa độ chính xác biên box (IoU cao).

---

## 5. Minh họa luồng Forward (PyTorch Pseudocode)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LocateAnythingVision(nn.Module):
    def __init__(self, moon_vit, num_queries=100, hidden_dim=256, num_known_classes=10):
        super().__init__()
        self.backbone = moon_vit  # Pretrained Vision Encoder từ LocateAnything
        vit_dim = moon_vit.embed_dim

        # Giảm chiều từ ViT về không gian nhẹ cho Detection Head
        self.visual_proj = nn.Sequential(
            nn.Linear(vit_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # Xử lý Input 2A: Visual Exemplar -> Prototype
        self.exemplar_pool_q = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.exemplar_attn = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)

        # Xử lý Input 2B: Class ID -> Prototype
        self.class_bank = nn.Embedding(num_known_classes, hidden_dim)

        # Object Queries + Lightweight Decoder
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.query_class_cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=8, dim_feedforward=1024, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=3)

        # Heads dự đoán song song
        self.box_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )
        self.logit_scale = nn.Parameter(torch.tensor(10.0))

    def encode_class_input(self, class_images=None, class_ids=None):
        """
        Tạo Prototype Vector P: [B, K_active, D] từ Input 2 (không dùng text).
        Có thể cache kết quả hàm này nếu class không đổi theo từng frame.
        """
        if class_images is not None:
            # class_images: [B, K_active, 3, H_s, W_s]
            B, K, C, H, W = class_images.shape
            feats = self.backbone(class_images.view(B * K, C, H, W))  # [B*K, M_s, D_v]
            feats = self.visual_proj(feats)                            # [B*K, M_s, D]
            pool_q = self.exemplar_pool_q.expand(B * K, -1, -1)        # [B*K, 1, D]
            proto, _ = self.exemplar_attn(pool_q, feats, feats)        # [B*K, 1, D]
            return F.normalize(proto.view(B, K, -1), dim=-1)

        if class_ids is not None:
            # class_ids: [B, K_active]
            return F.normalize(self.class_bank(class_ids), dim=-1)

        raise ValueError("Cần truyền class_images hoặc class_ids cho Input 2.")

    def forward(self, target_image, class_images=None, class_ids=None, cached_prototypes=None):
        B = target_image.shape[0]

        # 1. Trích xuất đặc trưng ảnh mục tiêu (Input 1)
        vis_feats = self.visual_proj(self.backbone(target_image))  # [B, M, D]

        # 2. Lấy vector đại diện class (Input 2)
        if cached_prototypes is not None:
            prototypes = cached_prototypes                         # [B, K_active, D]
        else:
            prototypes = self.encode_class_input(class_images, class_ids)

        # 3. Điều kiện hóa Object Queries theo Input 2
        queries = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)  # [B, N, D]
        cond_q, _ = self.query_class_cross_attn(queries, prototypes, prototypes)
        queries = queries + cond_q

        # 4. Giải mã song song toàn bộ N boxes trong 1 bước
        hs = self.decoder(tgt=queries, memory=vis_feats)           # [B, N, D]

        # 5. Xuất tọa độ và độ khớp class
        pred_boxes = self.box_head(hs).sigmoid()                   # [B, N, 4]
        hs_norm = F.normalize(hs, dim=-1)
        pred_logits = self.logit_scale * torch.bmm(hs_norm, prototypes.transpose(1, 2))  # [B, N, K_active]

        return pred_boxes, pred_logits
```

---

## 6. So sánh với YOLO bình thường (YOLOv8 / YOLO11 / YOLOv10)

| Tiêu chí so sánh | LocateAnything-Vision (Thiết kế trên) | YOLO bình thường (YOLOv8 / YOLO11) |
| :--- | :--- | :--- |
| **Kiến trúc cốt lõi** | Vision Transformer (`Moon-ViT`) + Query-based Transformer Decoder nhẹ | CNN Backbone (`CSPDarknet` / `C2f` / `C3k2`) + PAN-FPN + Decoupled Conv Head |
| **Số lượng Input** | **2 Input**: Ảnh mục tiêu + Input chỉ định class (Ảnh mẫu hoặc Class ID) | **1 Input**: Chỉ ảnh mục tiêu (tập class bị đóng cứng trong lớp Conv cuối) |
| **Tính linh hoạt của Class** | **Cao**: Có thể bật/tắt class cần tìm lúc suy luận; nếu dùng Mode A (Visual Exemplar) có thể nhận diện class mới bằng ảnh mẫu mà không cần train lại toàn mạng. | **Thấp (Closed-set)**: Muốn thêm hoặc đổi class mới bắt buộc phải sửa head và train lại; luôn tính xác suất cho toàn bộ $K$ class dù chỉ cần 1 class. |
| **Cách dự đoán Box** | **Set Prediction (Hungarian Matching)**: Dự đoán $N$ box song song, tự triệt tiêu trùng lặp qua Self-Attention $\rightarrow$ **không cần NMS**. | **Dense Grid Prediction**: Dự đoán trên hàng nghìn anchor/grid cell ($80\times80 + 40\times40 + 20\times20 = 8400$ điểm) $\rightarrow$ **bắt buộc cần NMS** (trừ YOLOv10 dùng dual-label assignment). |
| **Tốc độ suy luận (FPS)** | **Nhanh hơn nhiều lần bản gốc LocateAnything** (từ 12.7 BPS $\rightarrow$ hàng chục/trăm FPS), tuy nhiên `ViT` vẫn nặng hơn CNN ở độ phân giải cao do Self-Attention có độ phức tạp $O(M^2)$ theo số patch. | **Cực nhanh (Baseline vàng về tốc độ)**: Conv2D tối ưu phần cứng cực tốt trên GPU, TensorRT INT8, Jetson, điện thoại và CPU; dễ đạt 100–500+ FPS. |
| **Khả năng tận dụng Pretrain** | **Rất mạnh**: Kế thừa trực tiếp `Moon-ViT` từ mô hình lớn đã học ngữ nghĩa và định vị tinh trên 138M queries / 785M boxes (đặc biệt mạnh ở IoU cao và phân biệt thuộc tính phức tạp). | Thường pretrain trên ImageNet/COCO; cần đủ lượng dữ liệu gán nhãn mới cho mỗi class đặc thù để đạt độ chính xác cao. |
| **Cảnh dày đặc / Vật thể nhỏ** | Phụ thuộc số query $N$ (ví dụ $N=300$ thì tối đa 300 box) và phải thêm SimpleFPN/Deformable Attn mới bắt vật thể siêu nhỏ tốt. | Đa tỷ lệ (P3/P4/P5) mặc định và dự đoán dày đặc trên lưới 8400 điểm nên bắt vật thể nhỏ và cực nhiều vật thể (>300 box) rất tự nhiên. |
| **Độ phức tạp triển khai Edge/CPU** | Trung bình – Khá (Transformer Attention tốn băng thông bộ nhớ trên chip nhúng yếu). | **Rất dễ** (hệ sinh thái Ultralytics, ONNX, TensorRT, NCNN, OpenVINO, CoreML hoàn thiện). |

---

## 7. Kết luận: Khi nào nên chọn kiến trúc nào?

1. **Chọn YOLO bình thường (YOLOv8 / YOLO11 / RT-DETR) khi:**
   * Tập class hoàn toàn cố định (ví dụ: chỉ detect `người`, `xe máy`, `biển số`), bạn có sẵn vài nghìn ảnh gán nhãn cho từng class.
   * Yêu cầu **FPS cực cao** hoặc chạy trên **thiết bị biên yếu / CPU / Jetson Nano / điện thoại**.
   * Số lượng vật thể trong một ảnh rất lớn (>300) hoặc nhiều vật thể siêu nhỏ.

2. **Chọn LocateAnything-Vision (Cách 1) khi:**
   * Bạn muốn **tận dụng sức mạnh biểu diễn không gian của `Moon-ViT`** (độ chính xác biên box IoU cao, khả năng phân biệt chi tiết tốt hơn backbone nhỏ).
   * Bạn muốn một đầu vào chỉ định class linh hoạt bằng **ảnh mẫu (Visual Exemplar)** (ví dụ: đưa 1 ảnh mẫu sản phẩm/linh kiện lỗi để model tìm các vị trí tương ứng trên ảnh dây chuyền mà không cần text).
   * Bạn chạy trên **GPU (server / workstation / Orin)** và cần tốc độ thực thi thời gian thực ổn định $O(1)$, nhanh gấp nhiều lần mô hình VLM gốc.
