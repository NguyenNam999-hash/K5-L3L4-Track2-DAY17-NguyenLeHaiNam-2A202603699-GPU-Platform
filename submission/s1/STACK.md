# S1 · Stack phần mềm–phần cứng của máy đo

Nguồn: [results/env.json](../../results/env.json) (`python run.py check env` trên Google Colab), cùng fingerprint trong mọi `results/s1/bench_*.json`.

## Chuỗi stack (từ dưới lên)

```text
┌────────────────────────────────────────────────────────────────────┐
│ Code của mình     lab/s1/pipeline.py (ResNet-18, CIFAR 64×64)       │
├────────────────────────────────────────────────────────────────────┤
│ Framework         PyTorch 2.14.1+cu130, torchvision                  │  Python 3.13.16
├────────────────────────────────────────────────────────────────────┤
│ Thư viện kernel   cuDNN 9.28 (torch.backends.cudnn = 92800), cuBLAS   │  đi kèm wheel
├────────────────────────────────────────────────────────────────────┤
│ CUDA runtime      CUDA 13.0 (torch.version.cuda = "13.0")            │  libcudart trong wheel
├────────────────────────────────────────────────────────────────────┤
│ Driver            NVIDIA 580.82.07 (kernel module + libcuda.so)      │  do host Colab cài
├────────────────────────────────────────────────────────────────────┤
│ OS / máy ảo       Linux 6.6.159+, x86_64, 2 vCPU                     │
├────────────────────────────────────────────────────────────────────┤
│ Phần cứng         Tesla T4 · Turing · compute capability 7.5 (sm_75) │
│                   15360 MiB VRAM · tensor core fp16, không có bf16   │
└────────────────────────────────────────────────────────────────────┘
```

Mỗi tầng chỉ nói chuyện với tầng ngay dưới: PyTorch gọi cuDNN/cuBLAS, các thư viện này cần CUDA runtime, runtime cần driver đủ mới, và driver điều khiển GPU. Có hai chỗ hay vỡ:

- **runtime ↔ driver**: tương thích theo *phiên bản*.
- **kernel đã biên dịch ↔ GPU**: tương thích theo *kiến trúc* (sm_XX).

Driver 580 hỗ trợ CUDA 13.x nên wheel `cu130` chạy được trên máy này.

## Câu 1 · Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

Ví dụ: wheel `cu130` nhưng driver chỉ hỗ trợ tới CUDA 12.x.

- **Lỗi thấy được:** `import torch` vẫn chạy được. Lỗi chỉ hiện ra khi khởi tạo CUDA:
  - `torch.cuda.is_available()` trả về `False`, kèm cảnh báo `The NVIDIA driver on your system is too old (found version 12xxx)…`;
  - hoặc lỗi gốc từ runtime: `CUDA driver version is insufficient for CUDA runtime version` (`cudaErrorInsufficientDriver`).
- **Tầng gây lỗi:** ranh giới giữa **CUDA runtime** (nằm trong wheel) và **driver** (libcuda.so / kernel module của host).
  - Runtime trong wheel yêu cầu một API driver mà driver cũ không có.
  - Code mình, cuDNN và GPU đều không sai.
- **Cách sửa:** cài wheel khớp với driver (ví dụ `cu126`), hoặc nâng driver. Trên Colab không tự nâng driver được, nên chỉ còn cách chọn wheel.

## Câu 2 · Image chỉ build cho `sm_90` chạy trên T4 (`sm_75`)

- **Kết quả:** container khởi động bình thường, `torch.cuda.is_available()` có thể vẫn `True`. Lỗi chỉ đến ở kernel đầu tiên:
  - PyTorch cảnh báo `Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation…`;
  - rồi báo `RuntimeError: CUDA error: no kernel image is available for execution on the device`.
- **Lý do:** binary chỉ chứa SASS cho Hopper (sm_90), không có SASS cho sm_75.
  - PTX chỉ tương thích **tiến**: PTX `compute_90` JIT được lên GPU mới hơn, nhưng không lùi xuống Turing được.
  - Kernel sm_90 còn có thể dùng tính năng T4 không có, như TMA, wgmma và FP8.
- **Tầng gây lỗi:** **kernel đã biên dịch (framework/thư viện) ↔ phần cứng**, không phải driver.
  - Driver mới đến đâu cũng không cứu được.
  - Phải build lại với `TORCH_CUDA_ARCH_LIST` có `7.5`, hoặc dùng wheel chính thức (đã gồm sm_75).
