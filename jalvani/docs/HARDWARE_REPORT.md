# Local hardware inspection · 1 December 2026

| Item | Observed value |
| --- | --- |
| Operating system | Microsoft Windows 11 Home Single Language, 10.0.26300 (build 26300) |
| CPU | AMD Ryzen 7 7840HS with Radeon 780M Graphics, 8 cores and 16 logical processors |
| System RAM | 15.29 GiB reported by Windows |
| NVIDIA GPU | GeForce RTX 4060 Laptop GPU, 8,188 MiB framebuffer memory reported by NVIDIA |
| Integrated GPU | AMD Radeon Graphics, 512 MiB adapter memory reported by Windows |
| NVIDIA driver | 617.14, reporting CUDA driver support through 13.4 |
| Python | 3.12.5, 64-bit, C:\Program Files\Python312\python.exe |
| PyTorch | Import succeeded, version 2.11.0+cu128, built for CUDA 12.8 |
| CUDA availability | torch.cuda.is_available() returned True in the inspected interpreter |
| Project volume | C: had 288.91 GiB free of 561.29 GiB at inspection |

Sources are Windows CIM, PowerShell drive statistics, NVIDIA System Management Interface and a Python runtime check.
