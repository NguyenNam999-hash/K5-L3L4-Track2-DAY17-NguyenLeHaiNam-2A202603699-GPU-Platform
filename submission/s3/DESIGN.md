# ParcelSort Vision: phân loại ảnh kiện hàng cho 120 hub LogiX-VN

> Số máy kiểm nằm trong [design.yaml](design.yaml), manifest trong [manifests/](manifests/).
>
> Mọi số có ghi **(S1)** lấy từ `results/s1.json` / `results/s1/bench_*.json`, mọi số có ghi **(S2)** lấy từ `results/s2.json`.
>
> Số có ghi **(giả định)** là ước lượng: mỗi giả định có lý do, và mục cuối có kịch bản khi giả định sai.

**Tóm tắt 30 giây:**

- Dùng lại đúng ResNet-18 đã tối ưu ở S1. Hiện app chạy cho **1 hub**, mục tiêu là **120 hub** ở đỉnh 2,400 ảnh/s, SLO p95 200 ms.
- Kết luận bất ngờ: **GPU không phải tầng đắt nhất.**
  - 1 T4 thừa sức chịu toàn bộ tải.
  - Tầng tốn tài nguyên nhất là tiền xử lý Python trên CPU (10 pod × 4 vCPU).
- Vì vậy thiết kế:
  - đẩy resize/normalise sang GPU (bài học `gpuprep` của S1);
  - scale GPU theo hàng đợi chứ không theo CPU (bài học S2);
  - chỉ ra điểm hòa vốn giữa suy luận trên GPU và trên CPU.

---

## 1. Ứng dụng và tải

**Ai dùng:** hệ thống chia chọn tự động ở hub. Mỗi kiện trên băng chuyền đi qua camera, ảnh được crop quanh kiện, model trả nhãn loại hàng (10 lớp), rồi bộ gạt (diverter) đẩy kiện vào đúng máng.

**Đường đi một request:**

```text
camera ──JPEG──▶ edge-gateway ──uint8 32×32──▶ hàng đợi ──▶ classifier (GPU) ──nhãn──▶ sorter-callback ──▶ PLC bộ gạt
          (giải mã + crop, CPU)                     (gom batch động)            (gọi API hub, IO)
```

**Tải (giả định, có lý do):**

| Đại lượng | Giá trị | Vì sao tin con số này |
|---|---:|---|
| Số hub | 120 | 1 hub hiện tại × 100 ≈ toàn mạng lưới hub cấp tỉnh. Làm tròn lên để dư |
| Ảnh/s mỗi hub ở đỉnh | 20 | 4 làn băng chuyền × 5 kiện/s ≈ 72k kiện/giờ/hub, đúng cỡ một sorter cross-belt cỡ vừa |
| **λ peak** | **2,400 ảnh/s** | 120 × 20 |
| peak / trung bình | 3 | Sản lượng dồn vào đợt chia chọn tối 18:00–22:00 trước giờ xe trục chạy. Trung bình 800 ảnh/s ≈ 69 triệu ảnh/ngày |
| **SLO p95** | **200 ms** | Băng chuyền 2 m/s, camera cách bộ gạt 0.4 m, nên có đúng 200 ms từ lúc chụp tới lúc phải có nhãn. Quá hạn thì kiện đi máng "kiểm tay" |

Một request là một ảnh. Ở đây không có người dùng ngồi chờ: SLO là ràng buộc vật lý của băng chuyền. Vì vậy request trễ không được *xếp hàng chờ*, mà phải *bỏ và chuyển kiện đi máng kiểm tay*.

## 2. Nút thắt nằm ở đâu, và mình biết bằng cách nào

| Bước | Loại | Bằng chứng |
|---|---|---|
| Giải mã JPEG + tìm và crop kiện | **CPU** (Pillow bằng C + logic Python) | Giống W1/W2 của S2. Phần Python giữ GIL nên phải dùng **process**, không phải thread |
| Resize 32→64 + normalise + ResNet-18 | **GPU** | **(S1)** `X_gpu_img_s = 22,418` ảnh/s ở batch 256, p95 **9.38 ms**. Batch 16 đạt **4,045** ảnh/s (tag `gpuprep`) |
| Gửi nhãn tới PLC của hub | **IO** | Giống W3 của S2: async đạt **5.84×** với 6 request đồng thời, tức 97 % mức lý tưởng |

**Số từ S1 quyết định thiết kế:**

- 2,400 ảnh/s chỉ bằng **11 %** của X_gpu = 22,418. Một T4 thừa sức chịu toàn bộ tải.
- Nhưng ở tải thật, request tới lẻ từng ảnh. Với cửa sổ gom 5 ms, mỗi replica chỉ gom được khoảng 6–16 ảnh mỗi batch.
- Vì vậy mình lấy X = **4,000** ảnh/s (mức batch 16 đo được) thay vì 22,418. Đây là đánh đổi throughput/latency thấy ở S1: tăng batch 16→256 làm throughput ×2.1 nhưng p95 từ 3.8 lên 27.7 ms.

**Số từ S2 quyết định thiết kế:**

- Amdahl W1: **s ≈ 0.12**.
- Hiệu suất process: 0.93 (n=2), 0.84 (n=4), **0.52 (n=8)**.
- Vì vậy mỗi pod gateway chạy **4 process** trên 4 vCPU thay vì một pod to 8–16 core. Speed-up theo Amdahl: S(4) = 1/(0.12 + 0.88/4) = **2.94**.
- Muốn thêm throughput thì scale *ngang* bằng thêm pod, không scale *dọc*.

**Bài học `gpuprep` (S1) áp dụng cho kiến trúc:**

- Gateway chỉ crop ra **uint8 32×32 (3 KB)** và gửi đi. Resize và normalise làm trên GPU, như tag `gpuprep` (train +15 %, infer ×3.2).
- Gửi float32 64×64 sẽ là 49 KB/ảnh, tức 118 MB/s ở đỉnh. Gửi uint8 32×32 chỉ 7.4 MB/s, ít hơn 16 lần, đồng thời bớt CPU ở gateway.

## 3. Sizing

Công thức: `replicas = ⌈λ·share / (X·ρ)⌉`, `L = λW`, λ = 2,400 ảnh/s.

| Tầng | Loại | X (ảnh/s/replica) | ρ | replicas peak | min | W (s) | L = λW | Cold start |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| edge-gateway | CPU | 350 | 0.7 | ⌈2400/245⌉ = ⌈9.80⌉ = **10** | 2 | 0.012 | **28.8** | 6 s |
| classifier | GPU | 4,000 | 0.5 | ⌈2400/2000⌉ = ⌈1.2⌉ = **2** | 2 | 0.012 | **28.8** | 45 s |
| sorter-callback | IO | 800 | 0.7 | ⌈2400/560⌉ = ⌈4.29⌉ = **5** | 2 | 0.060 | **144** | 3 s |

**Nguồn của X:**

- **gateway:** 120 ảnh/s mỗi process (giả định: ~8.3 ms để giải mã một ảnh 640×480 và crop) × S(4) = 2.94 từ Amdahl S2, ra 353, lấy **350**.
- **classifier:** S1 batch 16 đo **4,045**, lấy **4,000**.
  - ρ = 0.5 vì mỗi replica phải chịu được 100 % tải khi replica kia chết: 4,000 ≥ 2,400.
- **callback:** 64 request đồng thời / 0.06 s = 1,066 về lý thuyết. S2 W3 async đạt 97 % mức lý tưởng. Lấy **800** để chừa phần cho mạng của các hub.

**Ngân sách latency:**

- Tổng W ≈ 12 + 12 + 60 = 84 ms ở trung vị, cộng mạng. Còn khoảng 100 ms cho hàng đợi và đuôi p95, vừa trong SLO 200 ms.
- Từ hàng đợi S2, policy theo queue giữ p95 chờ **2 s** trên trace mô phỏng có `T_cold` 0.27 s.
  - Đó là đơn vị giây của simulator (SLO 2 s), không phải mili giây của ứng dụng này.
  - Mình chỉ dùng kết luận định tính: **phải scale theo hàng đợi**.

**Headroom λ·T_cold:**

- Phần model warm-up **(S1)**: `T_cold = 0.269 s`, nên λ·T_cold = 2,400 × 0.269 ≈ **646 ảnh**. Tức khoảng một phần tư giây backlog: không đáng lo.
- Cả pod GPU (pull image đã cache, import torch, CUDA init, rồi 0.27 s warm-up) ≈ **45 s** (giả định), nên λ·T_cold = 2,400 × 45 = **108,000 ảnh**.
  - Không thể chỉ dựa vào scale phản ứng.
  - Vì vậy: min = 2 replica luôn chạy với ρ = 0.5 (chịu ngay được 1.67× tải đỉnh) và cron pre-scale lên 3 lúc 17:30.
- Nếu dùng `torch.compile` (cold **24.8 s** ở S1), mỗi pod mới còn cộng thêm 24.8 s. Đó là lý do export `chlast` chứ không phải `compile`.

**VRAM:**

- ResNet-18 có 11.7 M tham số, fp16 nên ≈ **23 MB**. Activation ở batch 64 với ảnh 64×64 cỡ vài chục MB.
- Tổng ≪ 15 GB của T4. Ứng dụng không có LLM nên không có KV cache.
- VRAM không phải ràng buộc, chỉ throughput và HA mới là ràng buộc.

## 4. Kiến trúc

```mermaid
flowchart LR
  subgraph HUB["120 hub (edge)"]
    CAM[camera làn 1..4]
    PLC[PLC bộ gạt]
  end
  subgraph K8S["Cụm Kubernetes (region HCM)"]
    GW["edge-gateway<br/>Deployment · 2–10 pod × 4 process<br/>HPA theo CPU 70%"]
    Q[("hàng đợi ảnh<br/>(Redis Streams / NATS)<br/>TTL 200 ms")]
    CL["classifier<br/>Deployment · 2–4 pod × 1 T4<br/>KEDA: queue depth + tuổi msg + cron"]
    CB["sorter-callback<br/>Deployment · 2–5 pod, asyncio<br/>scale theo concurrency"]
    TR["retrain-nightly<br/>Job qua Kueue · T4 spot"]
    OBJ[("object storage<br/>ảnh cần gán nhãn lại")]
  end
  CAM -- JPEG --> GW -- "uint8 32×32" --> Q --> CL -- nhãn --> CB --> PLC
  CL -. "ảnh độ tin cậy thấp" .-> OBJ -.-> TR -. "model mới, shadow → canary" .-> CL
```

| Tầng | Kiểu | Scale theo | Vì sao |
|---|---|---|---|
| edge-gateway | Deployment + HPA | **CPU 70 %** | Tầng này thật sự CPU-bound (giải mã ảnh), nên CPU tỉ lệ với tải. Đây là chỗ *được* dùng CPU |
| classifier | Deployment + KEDA ScaledObject | **queue depth + tuổi message cũ nhất + cron** | GPU-bound, nhưng CPU của pod chỉ là một luồng điều phối batch. **(S2)**: policy CPU để hàng đợi lên 1,206, p95 chờ **145 s**, còn policy queue chỉ **2 s** |
| sorter-callback | Deployment + KEDA | **concurrency** (in-flight) | IO-bound: CPU gần 0 kể cả khi nghẽn, đúng lỗi của `policy_cpu` ở S2 (CPU chỉ 0.06–0.15 trong khi hàng đợi > 1,000) |
| retrain | Job qua Kueue | lịch (đêm) | Batch, không phục vụ online |

**Vì sao không dùng InferenceService/serverless cho classifier:** scale-to-zero vô nghĩa khi hub chạy 24/7. Một cold start 45 s (108k ảnh) là không chấp nhận được.

**Hàng đợi có TTL 200 ms:** message quá hạn bị bỏ, kiện đi máng kiểm tay. Như vậy không bao giờ có backlog "chết" làm trễ dây chuyền, và đây là điểm khác với simulator S2, nơi mọi task đều được phục vụ.

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

**Loại: T4** (16 GB, sm_75, tensor core fp16).

- Đủ thừa: 2,400 / (2 × 4,000) = **30 %** tận dụng ở đỉnh.
- Rẻ, và đúng GPU mình đã đo ở S1. Toàn bộ số X và T_cold đều từ T4, nên không phải ngoại suy sang GPU khác.
- L4/A10 nhanh hơn nhưng với tải này chỉ tăng tiền.

**Số lượng: 2 thường trực, tối đa 4.**

- Lý do có 2 là **HA** chứ không phải throughput.
- 2 pod đặt trên 2 node khác nhau (`podAntiAffinity`), có PDB `minAvailable: 1`.

**Chia sẻ: `dedicated` (1 pod : 1 GPU).** Đã cân nhắc các phương án khác:

- **MIG:** không có trên T4 (chỉ A100/H100/A30).
- **Time-slicing:** cho 2 replica chung 1 GPU tiết kiệm được 1 GPU, nhưng mất HA (một node chết là mất cả hai). Thêm nữa, time-slicing không cô lập bộ nhớ, nên một job khác OOM có thể kéo serving chết theo.
- **MPS:** hợp lý nếu muốn chạy nhiều process serving trên 1 GPU. Nhưng ở 30 % tận dụng thì chưa cần.

**Nhiều team, quota (Kueue):**

- Serving **không** đi qua Kueue: nó là Deployment luôn chạy, có node pool T4 on-demand riêng.
- Retrain đêm đi qua `ClusterQueue vision-training` với flavor `t4-spot`, `nominalQuota: 2` GPU, và `cohort: ml-platform` để mượn GPU rảnh của team khác (tối đa thêm 2).
- **(S1)** train đạt 3,382–3,413 ảnh/s. 10 epoch trên 1 triệu ảnh ≈ 10 × 293 s ≈ **49 phút trên 1 T4 spot**, nên retrain không tranh GPU với serving.

## 6. Manifest

| File | Nội dung |
|---|---|
| [manifests/classifier.yaml](manifests/classifier.yaml) | Deployment + Service + PDB của tầng GPU. `nvidia.com/gpu: 1`, `maxUnavailable: 0`, anti-affinity. **readinessProbe** `/ready` chỉ trả 200 sau khi load weights, `half()`, `channels_last` và chạy 1 batch giả (đúng phần T_cold 0.27 s của S1). `startupProbe` cho tối đa 120 s |
| [manifests/classifier-autoscale.yaml](manifests/classifier-autoscale.yaml) | KEDA ScaledObject 2–4 replica. 3 trigger: queue depth > 58 (≈ 2 × L), tuổi message > 100 ms, cron 17:30–22:00 lên 3. Scale up ngay, scale down chậm (300 s, mỗi 120 s bớt 1 pod), cùng logic giữ khuyến nghị trong khoảng một cold start như `policy_queue` của mình |
| [manifests/gateway.yaml](manifests/gateway.yaml) | Deployment gateway 4 process `spawn`/pod + HPA CPU 70 % (= ρ) |
| [manifests/kueue-retrain.yaml](manifests/kueue-retrain.yaml) | ResourceFlavor `t4-spot`, ClusterQueue có cohort, LocalQueue, Job retrain `suspend: true` để Kueue quản lý |

## 7. Khi nó hỏng (riêng của ứng dụng này)

| # | Tình huống | Phát hiện (metric) | Phản ứng |
|---|---|---|---|
| 1 | **Lệch phân phối theo hub:** đèn ca đêm hoặc ống kính bám bụi. Model vẫn trả nhãn, nhưng nhãn sai | Theo từng hub: trung bình max-softmax giảm > 0.1 so với 7 ngày trước; tỉ lệ "kiểm tay báo sai nhãn" > 2 % | Chuyển *riêng hub đó* sang máng mặc định, báo đội hub lau camera, đẩy ảnh vào object storage để gán nhãn lại cho retrain đêm |
| 2 | **Đợt xe trục 18:00:** tải ×3 trong vài phút, nhanh hơn cold start 45 s của pod GPU (backlog 108,000 ảnh) | Tuổi message cũ nhất > 100 ms (cảnh báo sớm, trước SLO 200 ms); queue depth > 58 | Cron pre-scale 17:30. ρ = 0.5 cho phép chịu ngay 1.67×. TTL 200 ms: kiện quá hạn đi máng kiểm tay thay vì làm trễ cả dây chuyền |
| 3 | **Model retrain đêm đổi dự đoán:** dữ liệu gán nhãn bẩn, hoặc ai đó bật `compile`/fp16 khác cấu hình | Shadow 1 giờ: agreement với model đang chạy < **98 %** (cùng guard của S1); canary có tỉ lệ kiểm tay báo sai cao hơn | Không promote, rollback image. `maxUnavailable: 0` + readiness sau warm-up nên rollback không rơi request |
| 4 | **PLC của một hub chậm** (mạng hub kém) chiếm hết slot đồng thời của callback | p95 callback theo hub > 150 ms; in-flight chạm giới hạn semaphore 64 | Circuit breaker theo hub (ngắt 30 s), hub đó tự chạy máng mặc định. Không để 1 hub chậm làm nghẽn 119 hub còn lại |

## 8. Chi phí và một phương án rẻ hơn

**Giá (giả định, cần kiểm lại theo bảng giá cloud):**

- Node T4 + 4 vCPU on-demand **$0.53/giờ**.
- vCPU thường **$0.04/giờ**, nên pod 4 vCPU = $0.16/giờ.

| | Ngày thường | Ngày sale (3×) |
|---|---:|---:|
| GPU-giờ | 2 × 24 + 1 × 4.5 (cron) = **52.5** | 2 × 24 + 2 × 6 = **60** |
| Tiền GPU | $27.83 | $31.80 |
| Gateway (trung bình ~4 pod × $0.16 × 24 h) | $15.36 | ~$46 |
| Callback (trung bình ~2 pod × $0.04 × 24 h) | $1.92 | ~$5 |
| **Tổng/ngày** | **$45.11** | ~$83 |
| Ảnh/ngày | 69.12 triệu | ~207 triệu |
| **$/1,000 request** | **$0.00065** | ~$0.0004 |

Nhận xét: GPU chiếm **62 %** tiền nhưng chỉ dùng **30 %** công suất. Lý do có GPU thứ hai là HA, không phải tải.

**Phương án rẻ hơn: suy luận trên CPU ngoài giờ đỉnh (hybrid).**

- Giả định, **chưa đo**: ResNet-18 64×64 trên pod 4 vCPU đạt ~500 ảnh/s. Sẽ đo bằng `python run.py s1 bench --dev --only infer` trên CPU, lượt không chấm.
- Chi phí suy luận trên CPU tỉ lệ với tải: $0.16 / (500 × 0.7) = **$0.000457/giờ cho mỗi ảnh/s**.
- Chi phí GPU gần như cố định: 2 × $0.53 = **$1.06/giờ**.
- **Điểm hòa vốn: λ ≈ 1.06 / 0.000457 ≈ 2,300 ảnh/s.**
  - Dưới mức này CPU rẻ hơn, trên mức này GPU rẻ hơn.
  - Đỉnh 2,400 của mình nằm *ngay trên* điểm hòa vốn. Trung bình ngoài giờ đỉnh (~480 ảnh/s) nằm *xa dưới*.
- Hybrid: GPU chỉ chạy 17:00–22:00 (2 × 5 = 10 GPU-giờ ≈ $5.30), ngoài giờ chạy CPU (≈ 480 × 19 h × 0.000457 ≈ $4.20).
  - Tổng tầng suy luận ≈ **$9.50/ngày so với $27.83**, tiết kiệm ~$18/ngày (~40 % tổng).
- **Cái giá phải trả:**
  1. Phải bật GPU trước đỉnh 45 s trở lên. Nếu cron trễ thì 108k ảnh đi máng kiểm tay.
  2. Hai đường suy luận (CPU fp32 và GPU fp16) phải giữ agreement ≥ 98 % với nhau, nên phải test cả hai.
  3. Ngày sale (7,200 ảnh/s) mà không có GPU thì cần ~21 pod CPU. Đắt hơn GPU, và độ trễ batch trên CPU (giả định 30–40 ms) ăn vào ngân sách 200 ms.
  4. Phức tạp vận hành tăng.
- Mình chọn **GPU thường trực** cho bản đầu vì đơn giản và an toàn. Hybrid là bước tối ưu thứ hai *sau khi đã đo* con số 500 ảnh/s.

## Khi giả định sai

| Nếu… | Thì… |
|---|---|
| Tải mỗi hub gấp đôi (40 ảnh/s, λ = 4,800) | classifier ⌈4800/2000⌉ = 3, gateway ⌈4800/245⌉ = 20, callback ⌈4800/560⌉ = 9. GPU vẫn rẻ, gateway tăng gấp đôi, và điểm hòa vốn nghiêng hẳn về GPU |
| Giải mã ảnh chậm gấp đôi (60 ảnh/s/process) | gateway X = 176, nên ⌈2400/123⌉ = 20 pod. Khi đó nên giải mã JPEG trên GPU (nvJPEG / `torchvision.io.decode_jpeg(device="cuda")`), đúng tinh thần `gpuprep` |
| SLO siết còn 100 ms (băng chuyền nhanh hơn) | Cửa sổ gom batch giảm còn 2 ms, X classifier giảm và có thể cần 3 GPU. Callback (60 ms) trở thành nút thắt, phải đặt callback ở edge cạnh PLC |
| Pod GPU cold start chỉ 10 s (image nhẹ, đã cache) | λ·T_cold = 24,000 ảnh. Có thể bỏ cron và giảm min về 2 không kèm pre-scale |
