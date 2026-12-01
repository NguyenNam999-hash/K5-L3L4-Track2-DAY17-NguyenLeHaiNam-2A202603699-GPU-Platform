# S2 · Findings

**Máy:** MacBook Apple M1 Pro, 8 core (6 performance + 2 efficiency), macOS (Darwin 27.0.0), Python 3.14.7, start method `spawn`.

**Nguồn số:**

- [results/s2.json](../../results/s2.json), được tổng hợp từ `results/s2/matrix.json`, `scale_w1_processes.json`, `shard.json`, `autoscale_cpu_sim.json` và `autoscale_queue_sim.json`.
- Dự đoán: [predictions.yaml](predictions.yaml), commit `b589253`.
  - `predictions_mtime` = 1796117976.6 sớm hơn thời điểm chạy matrix = 1796118323.6, tức file dự đoán được lưu **~347 s trước** khi đo.
  - `predictions_sha` = `2a36cbd170e0da0e` được ghi lại trong matrix.

## 1 · Dự đoán so với đo (n_workers = 6)

Speed-up = thời gian chạy tuần tự / thời gian theo từng cách. W1 và W2 có 16 task mỗi loại, W3 có 96 task.

| Ô | Dự đoán | Đo | Lệch | Đánh giá |
|---|---:|---:|---:|---|
| W1 threads | 0.95 | **1.08** | +0.13 | gần đúng |
| W1 processes | 3.5 | **3.80** | +0.30 | gần đúng |
| W1 async | 1.0 | **1.05** | +0.05 | đúng |
| W2 threads | 3.5 | **5.11** | +1.61 | **sai: thấp hơn thực tế nhiều** |
| W2 processes | 3.0 | **3.35** | +0.35 | gần đúng |
| W2 async | 1.0 | **1.01** | 0 | đúng |
| W3 threads | 5.5 | **5.85** | +0.35 | gần đúng |
| W3 processes | 4.5 | **5.18** | +0.68 | **hơi thấp** |
| W3 async | 5.8 | **5.84** | 0 | đúng |

Thời gian tuyệt đối (s), lấy từ `matrix.seconds`:

| | sequential | threads | processes | async |
|---|---:|---:|---:|---:|
| W1 | 1.852 | 1.711 | 0.488 | 1.772 |
| W2 | 1.107 | 0.217 | 0.330 | 1.097 |
| W3 | 6.071 | 1.037 | 1.173 | 1.039 |

### Giải thích các ô đoán sai

**W2 threads: đoán 3.5×, đo 5.11×.**

- Mình đã giới hạn trần ở 16 task / 6 worker = 3 vòng, tức tối đa 5.33×. Sau đó còn trừ thêm vì nghĩ băng thông bộ nhớ sẽ chặn. Đó là chỗ sai.
- `hashlib.sha256` nhả GIL khi băm buffer lớn (khối 1 MB), nên 6 thread chạy song song thật trên 6 P-core.
- Băng thông bộ nhớ M1 Pro (~200 GB/s) lớn hơn rất nhiều so với tốc độ SHA-256 trên 6 core (6 × ~2 GB/s nhờ lệnh SHA của ARMv8). Vì vậy bộ nhớ **không** phải nút thắt.
- Đo được 5.11× = 96 % mức trần 5.33× theo số vòng.
- Bài học: trước khi viện tới một nút thắt (ở đây là băng thông bộ nhớ), phải ước lượng độ lớn của nó.

**W2 threads (5.11×) nhanh hơn W2 processes (3.35×).** Mình đã đoán đúng thứ tự này. Processes thua vì:

1. Mỗi worker spawn một interpreter mới rồi import lại module. Với job chỉ dài 1.1 s thì phần khởi động này chiếm tỉ lệ lớn.
2. Kết quả phải pickle qua IPC.

**W3 processes: đoán 4.5×, đo 5.18×.**

- Mình đã ước chi phí spawn quá cao.
- W3 có 96 task × 60 ms = 16 vòng chờ, tổng 6.07 s. Chi phí khởi động 6 process (~0.1–0.2 s) chỉ chiếm khoảng 10–15 % của 1.17 s, nên speed-up vẫn gần trần 6×.

**Các ô đúng đều theo đúng mô hình GIL:**

- W1 threads/async ≈ 1×: Python thuần giữ GIL, và coroutine không có `await` thì chạy tuần tự trong event loop.
- W3 async ≈ threads ≈ 5.85×: chỉ chờ IO, và cả hai đều giới hạn 6 request đồng thời (`asyncio.Semaphore(n)` trong [executors.py](../../lab/s2/executors.py)).
- W1 threads đo 1.08×, hơi trên 1. Đó là nhiễu trong một lần đo 1.8 s, không phải song song thật.

## 2 · Đường scaling W1 và hệ số Amdahl `s`

`python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8`

| n | Thời gian (s) | S(n) | Hiệu suất S/n | `s` suy từ điểm này |
|---:|---:|---:|---:|---:|
| 1 | 1.932 | 1.00 | 1.00 | — |
| 2 | 1.040 | 1.86 | 0.93 | 0.076 |
| 4 | 0.574 | 3.36 | 0.84 | 0.063 |
| 8 | 0.465 | 4.15 | 0.52 | 0.132 |

Mình fit `S(n) = 1 / (s + (1−s)/n)` bằng bình phương tối thiểu trên 4 điểm, được **s ≈ 0.12**.

- Trần lý thuyết là 1/s ≈ 8.3×.
- Mô hình dự đoán S(6) = 3.74×, khớp với ô W1 processes trong matrix (**3.80×**).

**`s` nói gì về phần không song song được:**

- Với n từ 1 đến 4, `s` chỉ khoảng **0.06–0.08**. Phần tuần tự thật gồm spawn pool, import lại module và pickle tham số/kết quả.
- `s` nhảy lên 0.13 ở n = 8, vì những lý do Amdahl không mô hình hoá:
  1. **Core không đồng nhất:** M1 Pro chỉ có 6 P-core. Worker thứ 7 và 8 chạy trên E-core chậm hơn khoảng 2–3 lần, và task nào rơi vào E-core sẽ quyết định thời điểm kết thúc.
  2. **Số task chia theo vòng:** 16 task / 8 worker = 2 vòng (trần 8×), còn 16 / 4 = 4 vòng (trần 4×). Không có thêm task để bù cho worker chậm.
- Vì vậy fit `s = 0.12` là **cận trên**: nó gộp chung "phần tuần tự" với "phần cứng không đồng nhất".
- **Ý nghĩa thực tế:** trên máy này, quá 6 process cho việc Python thuần thì gần như không được thêm gì. Hiệu suất rơi từ 0.84 xuống 0.52. S3 dùng đúng điều này khi chọn số process tiền xử lý cho mỗi pod.

## 3 · Shard (bậc 5)

`python run.py s2 shard`: 4 process, 6,000 kiện.

| processed_once | duplicates | missing | imbalance | per worker |
|---:|---:|---:|---:|---|
| 6,000 | 0 | 0 | **1.02×** | 1,535 / 1,474 / 1,464 / 1,527 |

Hai lỗi đã sửa trong [shard.py](../../lab/s2/shard.py):

1. **Mất/trùng kiện:** `hash(str)` của Python được salt theo từng process (`PYTHONHASHSEED`). Dưới `spawn`, các worker không đồng ý ai sở hữu kiện nào. Đổi sang `zlib.crc32`, vốn ổn định giữa các process.
2. **Lệch tải:** khóa theo kho (`HCM`, …) dồn ~45 % số kiện vào một worker. Đổi sang khóa theo mã kiện đầy đủ (duy nhất), phân tán đều.

## 4 · Policy A (CPU) so với policy B (queue)

Cùng seed **1462** (lấy từ MSSV), cùng trace, cùng `T_cold = 0.269 s`. Đây là cold start đo thật từ `results/s1.json` (tag `chlast`). Chi phí = worker-giây + 0.2 × số giây chờ vượt SLO 2 s.

| | A · `policy_cpu` (kiểu HPA) | B · `policy_queue` (của mình) |
|---|---:|---:|
| p95 thời gian chờ | **145 s** | **2 s** |
| Tỉ lệ vi phạm SLO | 93.2 % | 0.72 % |
| worker-giây | 228 | 270 |
| late task-giây | 129,729 | 13 |
| **Chi phí** | **26,173.8** | **272.6** (rẻ hơn ~96×) |
| Số lần đổi quy mô | 0 | 9 |
| Số worker (min / max) | 1 / 1 | 1 / 7 |
| Hàng đợi dài nhất | 1,206 | 69 |
| Thời gian xả hết việc | 228 s | 90 s |

Cả hai policy đều phục vụ đủ 1,811 task.

**Vì sao A không phản ứng:**

- Việc của worker là IO-bound, nên CPU đo được chỉ dao động 0.056–0.15, luôn dưới ngưỡng scale-up.
- Hàng đợi tăng tới 1,206 task nhưng A vẫn giữ **1 worker suốt 228 s**.
- A tốn ít worker-giây hơn (228 so với 270), nhưng trả giá 129,729 task-giây trễ.

**B làm gì** (xem [policy.py](../../lab/s2/policy.py)):

- **Ước lượng λ** từ số task đã phục vụ, cộng với tốc độ hàng đợi tăng giữa hai lần quyết định.
- **Tính số worker cần:**
  - `desired = ⌈(λ + waiting/DECIDE_EVERY) / capacity⌉`, tức đủ cho luồng đều cộng với đủ để xả backlog trong một chu kỳ quyết định 5 s.
  - So với `ready + starting` để không đếm thiếu, cũng không đếm hai lần các worker đang khởi động.
- **Scale up ngay**, nhưng **scale down chậm:** chỉ giảm khi khuyến nghị thấp hơn đã giữ nguyên trong khoảng một cold start (`hold = clamp(cold_s, 5 s, 30 s)`). Mục đích là tránh phải trả cold start lần nữa khi đợt tải kế tiếp tới.
- **Không hard-code** theo trace hay seed. Grader công khai chạy 6 seed, và chi phí của B nằm trong khoảng ×0.43–×0.86 so với policy tham chiếu.

**Đánh đổi:**

- B tiêu thêm 42 worker-giây (+18 %) để giảm 99.99 % late task-giây.
- Với `T_cold` nhỏ như của mình (0.27 s), scale theo phản ứng là đủ.
- Nếu dùng `compile` (cold 24.8 s), headroom `λ·T_cold` lớn hơn khoảng 92 lần. Khi đó B phải giữ nhiều worker hơn (hold dài hơn, tối đa 30 s), và chênh lệch chi phí giữa A và B còn lớn hơn nữa.
