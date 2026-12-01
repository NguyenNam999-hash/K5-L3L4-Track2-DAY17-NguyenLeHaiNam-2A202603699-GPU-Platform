# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Nguyễn Lê Hải Nam
- **MSSV:** 2A202603699 (`submission/student.txt`, dùng chung trên Colab và laptop; seed S2 = 1462)
- **Lớp:** _L3A_
- **Email:** _nam.nlh2001@gmail.com_
- **Link repo bài nộp:** <https://github.com/NguyenNam999-hash/K5-L3L4-Track2-DAY17-NguyenLeHaiNam-2A202603699-GPU-Platform>
- **Ngày học Day17 theo lịch lớp:** _01/12_
- **Môi trường S1:** Google Colab, Tesla T4 (sm_75, 15 GB), driver 580.82.07, CUDA 13.0, PyTorch 2.14.1, 2 vCPU. Xem [results/env.json](../../results/env.json).
- **Môi trường S2:** MacBook Apple M1 Pro (6 P-core + 2 E-core), macOS, Python 3.14.7, start method `spawn`. Xem [results/local.json](../../results/local.json).
- **Nguồn S1:** **số đo GPU thật của mình** (không dùng fixture). `results/s1.json` có `valid: true`, `gpu: "Tesla T4"`.

## 2. Tóm tắt cách làm

1. **S1:**
   - Profile baseline trước: chờ dữ liệu 6.3 ms so với tính 17.6 ms mỗi step.
   - Sau đó leo một "bậc thang" 8 thay đổi, mỗi bậc thêm đúng một yếu tố: nosync, gpuprep, infer256, amp, chlast, train64, workers, compile.
   - Export tag `chlast`: inference **22,418 ảnh/s** (12.56× baseline), cold start **0.27 s**.
2. **S2:**
   - Lưu dự đoán cho 6 worker, đo matrix 12/12.
   - Sửa `demo_spawn` (thêm guard `__main__`), `run_processes` (hàm pickle được thay cho lambda), `run_async` (Semaphore + gather).
   - Sửa shard: dùng crc32 thay `hash()`, khóa theo mã kiện thay vì theo kho.
   - Viết `policy_queue` scale theo hàng đợi.
3. **S3:**
   - Dùng lại model S1 cho bài toán phân loại ảnh kiện ở 120 hub (λ = 2,400 ảnh/s, SLO 200 ms).
   - Sizing 3 tầng, viết 4 manifest.
   - Kết luận chính: GPU không phải tầng đắt nhất. Điểm hòa vốn GPU/CPU ở khoảng 2,300 ảnh/s.

**Checkpoint:** CP1–CP5 đều có sản phẩm. Theo `python run.py status`, mọi mục đều ●.

**Giới hạn bằng chứng:**

- Các tag S1 đo trong cùng một phiên Colab bằng biến `S1_STEP` trên cùng một commit code (`6b91357`), không phải một commit cho mỗi tag.
- GPU Colab dùng chung nên có nhiễu ±5 % đến 30 % giữa các lần đo (xem phần `nosync` trong OPTIMISE).
- Nhiều số trong S3 là **giả định**: 120 ảnh/s mỗi process giải mã, 500 ảnh/s cho suy luận trên CPU, cold start pod 45 s, và giá cloud. Các giả định này đã ghi rõ trong DESIGN.

## 3. Kết quả và bằng chứng

### S1: GPU

- **Phân tích:** [STACK.md](../../submission/s1/STACK.md) · [OPTIMISE.md](../../submission/s1/OPTIMISE.md) · [s1.json](../../results/s1.json)
- **Baseline:** [bench_baseline.json](../../results/s1/bench_baseline.json) và profile [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) (+ `trace_baseline.json`).
- **Các tag tối ưu:** `bench_{nosync,gpuprep,infer256,amp,chlast,train64,workers,compile}.json` trong [results/s1/](../../results/s1/). Cả 8 tag đều `valid: true`, agreement ≥ 0.9985.
- **Tag export:** `chlast`, với X = 22,418 ảnh/s, p95 9.38 ms, T_cold 0.269 s.
- **Thay đổi không giúp ích:**
  - `workers`: +2–5 % nằm trong nhiễu, và p95 tệ hơn (8.29 → 9.45 ms). Sau `gpuprep`, DataLoader không còn việc CPU nặng nào để song song hoá trên 2 vCPU.
  - `amp` với train ở batch 16: −5 %.
  - `compile`: +3 % throughput nhưng cold start tăng **75×** (24.8 s).

### S2: Cụm worker

- **Dự đoán:** [predictions.yaml](../../submission/s2/predictions.yaml) (commit `b589253`). `matrix.json` ghi `predictions_mtime`, cho thấy file được lưu **~347 s trước** khi chạy matrix; `predictions_sha` = `2a36cbd170e0da0e`.
  - Lưu ý trung thực: file dự đoán và kết quả matrix nằm trong **cùng một commit**, không phải commit dự đoán riêng trước. Bằng chứng thứ tự là mtime/sha do harness ghi lại.
- **Phân tích:** [FINDINGS.md](../../submission/s2/FINDINGS.md) · [s2.json](../../results/s2.json)
- **Spawn:** [lab/s2/demo_spawn.py](../../lab/s2/demo_spawn.py), chạy `python run.py s2 spawn`.
- **Matrix:** [matrix.json](../../results/s2/matrix.json).
  - W1 processes 3.80×; W2 threads 5.11×; W3 async 5.84×.
  - Ô đoán sai nhiều nhất: W2 threads, đoán 3.5×.
- **Scaling:** [scale_w1_processes.json](../../results/s2/scale_w1_processes.json). Fit Amdahl được **s ≈ 0.12**; hiệu suất rơi còn 0.52 ở 8 process do chỉ có 6 P-core.
- **Shard:** [shard.json](../../results/s2/shard.json). 6,000/6,000 kiện, 0 trùng, 0 mất, imbalance 1.02×.
- **Policy:** [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) so với [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json).
  - p95 chờ 145 s so với **2 s**.
  - Chi phí 26,173.8 so với **272.6**.

### S3: Thiết kế scale

- **Ứng dụng:** ParcelSort Vision, phân loại ảnh kiện hàng cho 120 hub LogiX-VN.
- **Sản phẩm:**
  - [design.yaml](../../submission/s3/design.yaml)
  - [DESIGN.md](../../submission/s3/DESIGN.md) (tám câu hỏi ở mục §1–§8, thêm mục "Khi giả định sai")
  - Manifest: [classifier.yaml](../../submission/s3/manifests/classifier.yaml) · [classifier-autoscale.yaml](../../submission/s3/manifests/classifier-autoscale.yaml) · [gateway.yaml](../../submission/s3/manifests/gateway.yaml) · [kueue-retrain.yaml](../../submission/s3/manifests/kueue-retrain.yaml)
- `python run.py s3 check`: **22/22**.
- Không làm bonus/YOLOX.

## 4. Quyết định kỹ thuật

1. **Export `chlast` chứ không phải `compile`** ([OPTIMISE.md](../../submission/s1/OPTIMISE.md), bậc 8).
   - Throughput gần như bằng nhau: 22,418 so với 22,297.
   - Nhưng cold start là 0.27 s so với 24.8 s. Cold start đi thẳng vào S2 (`T_cold` của simulator) và S3 (headroom λ·T_cold), nên chọn cold start thấp.
2. **Resize/normalise trên GPU (`gpuprep`).** Đây là bước duy nhất tăng cả train (+15 %) lẫn infer (×3.2) mà agreement vẫn 1.000, vì làm tròn y hệt PIL. S3 dùng lại ý này: gateway chỉ gửi uint8 32×32.
3. **`policy_queue`:**
   - Ước lượng λ từ số task đã phục vụ cộng tốc độ hàng đợi tăng.
   - Tính `⌈(λ + waiting/5)/capacity⌉`.
   - Scale up ngay, scale down chỉ sau khi khuyến nghị thấp hơn đã giữ được khoảng một cold start.
   - Không hard-code seed. Trên 6 seed công khai, chi phí bằng ×0.43–×0.86 so với policy tham chiếu.
4. **4 process mỗi pod gateway trong S3,** dựa trên đường scaling S2 (hiệu suất 0.84 ở n = 4, 0.52 ở n = 8).

**Con số mình bảo vệ trong vấn đáp: `T_cold_s = 0.269 s`.**

- **Nguồn:** `results/s1/bench_chlast.json` → `infer.cold_start_s`, export sang `results/s1.json`.
- **Đơn vị:** giây.
- **Đo thế nào:** thời gian thực, có `cuda.synchronize`, cho pass 1 của `lab/s1/bench.py`. Gồm dựng ResNet-18, load state dict, `prepare_for_inference` (lên GPU, `half`, `channels_last`) và batch đầu tiên (khởi tạo cuDNN).
- **Đổi điều kiện thì sao:**
  - Bật `compile`: tăng lên 24.8 s.
  - Trong S2, simulator dùng đúng 0.269 s làm thời gian worker khởi động. Nếu T_cold lớn hơn, `policy_queue` giữ worker lâu hơn trước khi scale down (`hold = clamp(cold_s, 5, 30)`).
  - Trong S3, headroom λ·T_cold = 2,400 × 0.269 ≈ 646 ảnh. Cả pod 45 s thì là 108,000 ảnh, và đó là lý do giữ min 2 replica GPU.

## 5. Khó khăn và cách xử lý

| Vấn đề | Dấu hiệu | Cách xử lý | Kiểm lại |
|---|---|---|---|
| `demo_spawn` hỏng trên macOS | Process con chạy lại code tạo pool khi import, gây lỗi bootstrapping | Đưa code vào `main()` dưới `if __name__ == "__main__"`, giữ `spawn` | `python run.py s2 spawn` chạy được |
| `run_processes` lỗi | `PicklingError` với lambda | Hàm module-level `_call(fn, task)` | matrix 12/12 ô |
| Shard mất/trùng kiện | Mỗi process spawn có salt `hash()` khác nhau | `zlib.crc32` | 0 trùng / 0 mất |
| Shard lệch tải | Kho HCM chiếm ~45 % | Khóa theo mã kiện | imbalance 1.02× |
| Đo S1 nhiễu | `nosync` làm infer giảm 29 % dù không đổi code inference | So nhiều chỉ số (p50 vs p95), coi chênh < ~10 % là nhiễu khi kết luận | Ghi rõ trong OPTIMISE |
| S2 autoscale ban đầu dùng T_cold của fixture | Chưa có `results/s1.json` | Chạy lại autoscale sau khi export S1 (commit `4bcd08e`) | `cold_s = 0.269` trong cả hai file autoscale |

## 6. Tự đánh giá

- **`python run.py grade` (ước tính điểm script phần D):** xem [results/score_public.json](../../results/score_public.json).
  - Kết quả hiện tại: **67/67** điểm script. Trước khi có S3 là 55/67; phần S3 consistency lên 12/12 khi `s3 check` = 22/22.
  - Đây **không** phải điểm chính thức: grader thật dùng seed ẩn, và 33 điểm phần J do TA chấm.
- **CP1–CP5:** đủ sản phẩm theo [SUBMISSION.md](../../SUBMISSION.md).
- **Điểm yếu tự nhận:**
  1. Dự đoán S2 và matrix cùng một commit.
  2. Tag S1 không có commit riêng cho từng tag.
  3. Giả định S3 về suy luận trên CPU (500 ảnh/s) chưa đo.
- **Công cụ AI:** Claude Code (Anthropic).
  - Dùng để đọc lỗi và gợi ý code khi sửa S1/S2.
  - **Với sự cho phép của TA**, dùng để soạn nháp `STACK.md`, `OPTIMISE.md`, `FINDINGS.md`, `design.yaml`, `DESIGN.md`, các manifest và báo cáo này, từ các file kết quả do `run.py` tạo ra.
  - AI không tạo hay sửa số đo nào trong `results/`. `score_public.json` do `python run.py grade` sinh ra.
  - Phần mình tự kiểm chứng: _(điền: ví dụ đối chiếu từng số với JSON, chạy `s3 check`, sửa giả định S3 theo hiểu biết của mình)_.

## 7. Tài liệu tham khảo

- Tài liệu trong repo: [README.md](../../README.md), [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md).
- PyTorch docs: AMP (`torch.autocast`, `GradScaler`), `channels_last` memory format, `torch.compile`.
- NVIDIA CUDA Compatibility Guide (driver ↔ runtime, SASS/PTX theo compute capability).
- Tài liệu Kubernetes (Deployment, probes, PDB, HPA v2), KEDA (ScaledObject: prometheus, cron), Kueue (ResourceFlavor, ClusterQueue, cohort).
- Giá GPU/vCPU trong S3 là giả định làm tròn theo bảng giá cloud công khai, cần kiểm lại trước khi dùng thật.
