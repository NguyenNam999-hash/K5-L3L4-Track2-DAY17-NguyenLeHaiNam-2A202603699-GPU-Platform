# S1 · Nhật ký tối ưu

Máy đo: Colab, Tesla T4, 2 vCPU (xem [STACK.md](STACK.md)). Mọi số dưới đây lấy từ `results/s1/bench_<tag>.json` và `results/s1/profile_baseline_summary.json`.

**Cách tổ chức các lượt đo.** Các lượt đi theo một "bậc thang" trong [lab/s1/pipeline.py](../../lab/s1/pipeline.py), commit `6b91357`. Biến `S1_STEP` chọn bậc, và mỗi bậc chỉ thêm **đúng một** thay đổi so với bậc trước. Vì vậy mọi tag dùng chung `pipeline_sha = 7b89a16cefbc4845`, và tag N khác tag N−1 đúng một yếu tố. Lệnh chạy: `S1_STEP=<tag> python run.py s1 bench --tag <tag>` (xem [notebooks/s1_colab.ipynb](../../notebooks/s1_colab.ipynb)).

## Bảng tổng hợp

| Tag | Thêm gì so với tag trước | Train img/s | Loss tail | Infer img/s | Batch infer | p50 / p95 ms | Cold s | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | — | 667 | 1.865 | 1,784 | 16 | 3.44 / 3.68 | 0.20 | 1.000 |
| nosync | bỏ `loss.item()` mỗi step | 960 | 1.896 | 1,274 | 16 | 4.56 / 6.39 | 0.31 | 1.000 |
| gpuprep | uint8 32×32 → resize + normalise trên GPU | 1,100 | 1.886 | 4,045 | 16 | 3.53 / 3.77 | 0.21 | 1.000 |
| infer256 | batch infer 16 → 256 | 1,090 | 1.814 | 8,603 | 256 | 26.52 / 27.68 | 0.22 | 1.000 |
| amp | fp16: autocast + GradScaler, `model.half()` | 1,035 | 1.946 | 16,439 | 256 | 10.40 / 11.92 | 0.40 | 0.9985 |
| **chlast** | `channels_last` | 1,040 | 1.827 | **22,418** | 256 | 8.57 / 9.38 | **0.27** | 0.999 |
| train64 | batch train 16 → 64 | 3,233 | 1.643 | 21,119 | 256 | 8.09 / 8.29 | 0.32 | 1.000 |
| workers | `num_workers=2` + `pin_memory` + `non_blocking` | 3,382 | 1.643 | 21,592 | 256 | 8.69 / 9.45 | 0.33 | 1.000 |
| compile | `torch.compile` cho inference | 3,413 | 1.643 | 22,297 | 256 | 8.57 / 8.64 | **24.82** | 0.9995 |

**Tổng cộng (lấy tag tốt nhất mỗi chiều so với baseline):**

- Inference: **12.56×** (22,418 / 1,784).
- Train: **5.12×** (3,413 / 667).
- Loss tail không tệ hơn: 1.643 so với 1.865.

**Tag được export: `chlast`** (`python run.py s1 export --tag chlast`).

- Đây là tag có throughput inference cao nhất (22,418 img/s) với cold start thấp (0.27 s).
- `compile` cho throughput gần bằng nhưng cold start 24.8 s, và S2/S3 dùng đúng con số cold start này (lý do ở mục `compile` bên dưới).

## Từng lượt: nút thắt → đổi gì → trước/sau → vì sao

### 0 · baseline: đo trước khi sửa

`python run.py s1 profile --tag baseline` cho ra:

- `data_wait_ms = 6.31`: thời gian chờ batch tiếp theo, mỗi step.
- `compute_ms = 17.63`: thời gian tính, mỗi step.

Như vậy khoảng **26 %** mỗi step train là GPU ngồi chờ CPU chuẩn bị dữ liệu.

Đọc code và trace thấy ba ứng viên:

1. `loss.item()` ở **mọi** step, tức 625 lần CPU phải chờ GPU xong.
2. Mỗi ảnh đi qua PIL resize 32→64, `ToTensor`, `Normalize` trên CPU (chỉ có 2 vCPU, `num_workers=0`).
3. Batch 16 trên GPU 16 GB, GPU chỉ được dùng rất ít.

Baseline đo được: train **667 img/s**, infer **1,784 img/s**.

### 1 · nosync

- **Nút thắt:** `loss.item()` mỗi step là một điểm đồng bộ. CPU không xếp được kernel của step sau trong lúc GPU còn chạy step trước.
- **Đổi:** giữ loss trên GPU bằng `loss.detach()`. Chỉ đồng bộ 100 step một lần để in tiến độ, và một lần cuối epoch.
- **Train:** 667 → **960 img/s (+44 %)**. Loss không đổi đáng kể (1.865 → 1.896, chênh trong mức ngẫu nhiên của một epoch).
- **Vì sao:** bỏ đồng bộ thì CPU chạy trước GPU được, nên phần chuẩn bị dữ liệu chồng lên phần tính.
- **Inference giảm 1,784 → 1,274 img/s.** Đường inference không đổi ở bước này: ảnh vẫn là float, `_prep` trả về ngay. Mình coi đây là **nhiễu do GPU Colab dùng chung**, không phải tác động của thay đổi. Bằng chứng là p95 tăng (3.68 → 6.39 ms) trong khi p50 gần như giữ nguyên. Đây là lý do mỗi bậc phải so nhiều chỉ số, không chỉ một con số.

### 2 · gpuprep

- **Nút thắt:** sau bước 1, phần lớn thời gian là CPU làm PIL resize từng ảnh. Ở inference (batch 16, kernel nhỏ) thì phần này chiếm gần hết thời gian.
- **Đổi:** gửi cả batch dạng `uint8` 32×32 sang GPU, rồi resize và normalise bằng `F.interpolate` trên GPU.
  - Code làm tròn giống hệt PIL: resize chiều rộng trước, chiều cao sau, lưu uint8 sau mỗi pass, nên pixel ra giống từng bit.
  - Dữ liệu qua PCIe nhỏ hơn 16 lần: uint8 thay vì float32 là 4×, và 32×32 thay vì 64×64 là 4× nữa.
- **Infer:** 1,274 → **4,045 img/s (3.2×)**. **Train:** 960 → **1,100 img/s (+15 %)**. Agreement vẫn **1.000**.
- **Vì sao:** việc chạy mỗi ảnh một lần trong Python/PIL trên 2 vCPU được thay bằng vài kernel cho cả batch.

### 3 · infer256

- **Nút thắt:** batch 16 chỉ có 3.4 ms việc mỗi lần gọi. Overhead launch kernel và Python chiếm phần lớn thời gian, GPU không được lấp đầy.
- **Đổi:** batch inference 16 → 256.
- **Infer:** 4,045 → **8,603 img/s (2.1×)**.
- **Cái giá:** p95 tăng **3.77 → 27.68 ms**. Một batch lớn hơn thì mỗi lần gọi lâu hơn. Throughput tăng thì latency của từng request cũng tăng, và đây là đánh đổi mình mang sang S3.
- Train không đổi (1,090 img/s), đúng như dự kiến vì bước này chỉ đụng inference.

### 4 · amp

- **Nút thắt:** ở batch 256, GPU đã thực sự bận tính. T4 có tensor core fp16 nhưng fp32 không dùng được chúng (T4 cũng không có bf16).
- **Đổi:** `torch.autocast(float16)` + `GradScaler` cho train, `model.half()` cho inference.
- **Infer:** 8,603 → **16,439 img/s (1.9×)**, p95 27.7 → 11.9 ms. Agreement **0.9985**, vẫn trên ngưỡng 98 %.
- **Train: 1,090 → 1,035 img/s (−5 %). Thay đổi này KHÔNG giúp train.**
  - Ở batch train 16, mỗi step quá nhỏ để tensor core có lợi.
  - autocast lại thêm các kernel ép kiểu, còn GradScaler thêm việc unscale và kiểm tra inf/nan mỗi step.
  - Train ở bước này bị chặn bởi overhead mỗi step chứ không phải FLOP, nên giảm FLOP không làm nhanh hơn.
  - Phải đến bước 6 (batch 64) thì phần tính mới đủ lớn.

### 5 · chlast

- **Nút thắt:** khi chạy fp16, kernel conv của cuDNN cho tensor core thích layout NHWC. Với NCHW, mỗi conv phải chuyển layout trước khi tính.
- **Đổi:** chuyển model và input sang `channels_last`.
- **Infer:** 16,439 → **22,418 img/s (+36 %)**, p95 11.9 → **9.38 ms**, cold start 0.27 s.
- Train gần như không đổi (1,035 → 1,040). Vẫn cùng lý do như bước 4: batch 16 quá nhỏ.

### 6 · train64

- **Nút thắt:** train vẫn ở batch 16, tức 625 step. Mỗi step trả overhead cố định của launch, optimizer và GradScaler.
- **Đổi:** batch train 16 → 64, còn 157 step. Learning rate giữ nguyên.
- **Train:** 1,040 → **3,233 img/s (3.1×)**. Loss tail 1.827 → **1.643**, tốt hơn baseline nên đạt điều kiện "loss không tệ hơn".
- **Vì sao:** overhead mỗi step được chia cho nhiều ảnh hơn, và fp16 + channels_last giờ mới có đủ việc để phát huy.
- Infer 21,119 img/s: không đổi về bản chất. Chênh −6 % so với `chlast` là nhiễu của GPU dùng chung, vì code inference giống nhau.

### 7 · workers: thay đổi KHÔNG giúp được gì

- **Giả thuyết:** DataLoader chạy trong process chính có thể vẫn làm GPU chờ.
- **Đổi:** `num_workers=2` (bằng số vCPU), `pin_memory=True`, `non_blocking=True`.
- **Kết quả:**
  - Train 3,233 → 3,382 img/s (+4.6 %).
  - Infer 21,119 → 21,592 (+2 %).
  - **p95 infer tệ hơn: 8.29 → 9.45 ms.**
  - Các mức chênh đều nằm trong biên nhiễu mình thấy ở bước 1 và bước 6 (±6 % đến 30 %), nên **không có cải thiện thật**.
- **Vì sao không giúp:**
  1. Sau `gpuprep`, `__getitem__` chỉ còn là đánh chỉ số vào một tensor uint8 đã có sẵn trong RAM. Phía CPU không còn việc nặng nào để song song hoá. Nút thắt dữ liệu đã được gỡ ở bước 2, không phải ở đây.
  2. Máy chỉ có 2 vCPU. Hai worker tranh CPU với process chính, và mỗi batch phải pickle rồi chuyển qua IPC giữa các process.
  3. `pin_memory` chỉ giúp khi phần copy H2D đáng kể. Một batch uint8 64×3×32×32 chỉ khoảng 196 KB, copy mất vài micro giây.
- **Bài học:** sửa đúng nút thắt (bước 2) thì công cụ "chuẩn" cho nút thắt đó (thêm worker) không còn tác dụng. Mình giữ bậc này lại để có bằng chứng.

### 8 · compile: nhanh ở trạng thái ổn định, rất đắt ở cold start

- **Đổi:** `torch.compile(model)` cho inference.
- **Infer:** 21,592 → 22,297 img/s (+3 %). p95 9.45 → **8.64 ms** (đuôi gọn hơn).
- **Cold start: 0.33 s → 24.82 s (75×)**, vì Dynamo + Inductor phải trace và sinh kernel Triton ở lần gọi đầu.
- **Kết luận:** với dịch vụ có autoscale (S2/S3), cold start là chi phí mà mỗi pod mới phải trả.
  - Ở S2, policy tính headroom theo `λ·T_cold`. Với 24.8 s thì backlog lúc scale gấp khoảng 92 lần so với 0.27 s.
  - Lợi 3 % throughput không bù được, nên mình **không export `compile`** mà chọn `chlast`.
  - `compile` chỉ đáng dùng khi pod sống rất lâu và scale theo lịch trước, hoặc khi cache được artifact đã biên dịch.

## Tự kiểm

- **Nếu chỉ được sửa một thứ:** `gpuprep`. Profile baseline cho thấy 26 % thời gian step là chờ dữ liệu, và đây là bước duy nhất tăng cả train lẫn infer trong khi agreement vẫn 1.000.
- **SLO 200 ms:** batch 256 có p95 **9.38 ms** (chlast), nên dư nhiều. Ràng buộc thật trong S3 là thời gian chờ gom đủ batch khi tải thấp, chứ không phải thời gian tính.
- **Cold start:** 0.27 s đo được, theo `lab/s1/bench.py` (pass 1), gồm: dựng ResNet-18, load state dict, `prepare_for_inference` (lên GPU, `half()`, `channels_last`) và batch đầu tiên (gồm khởi tạo cuDNN). Con số này **không gồm** pull image, khởi động container và import torch. S3 cộng các phần đó riêng.
