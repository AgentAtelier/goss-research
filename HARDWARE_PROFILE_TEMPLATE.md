# Hardware Profile Template — characterizing a new target GPU

Fill this out **before** porting kernels, choosing quantization formats, or designing a VRAM/paging layout for a new GPU.

---

## 1. Device Identity & Toolchain

| Field | Value |
|---|---|
| GPU Model & Architecture | *(e.g. AMD RX 7900 XTX / `gfx1100`, NVIDIA RTX 4090 / Ada, Apple M3 Max)* |
| Compute Units / SMs & Wave/Warp Size | |
| Usable VRAM (`free` after driver/display) | |
| Register File / Shared Memory (LDS) per CU/SM | |
| Compiler / Runtime Stack | *(e.g. ROCm X.Y, CUDA X.Y, Metal)* |
| Native Low-Precision Matrix/Dot Instructions | *(e.g. WMMA FP16/BF16/INT8, Tensor Core FP8/FP4, `sdot4`)* |

## 2. Empirical Memory & Cache Ceilings (Measured, Not Datasheet)

| Metric | Measured Result | Measurement Method |
|---|---:|---|
| Sustained Device Read Bandwidth (GB/s) | | Large coalesced copy / GEMV |
| Sustained Device Read+Write Bandwidth (GB/s) | | |
| LLC / L2 / Infinity Cache Effective Size & Cliff | | Working-set sweep (`16 MiB .. 512 MiB`) |
| Host-to-Device (PCIe / Unified) Sustained BW (GB/s) | | `hipMemcpyAsync` / `cudaMemcpyAsync` |
| Device-to-Host Sustained BW (GB/s) | | |
| Concurrent Copy + Compute Overlap Penalty (%) | | |

## 3. Power, Clock, & Numerical Stability Envelope

| Parameter | Baseline (Stock) | Tuned Testbed (if any) |
|---|---:|---:|
| Board Power Cap (W) | | |
| Voltage Offset / Clock Lock | | |
| Steady-State Core Clock under 60s GEMM (MHz) | | |
| Steady-State Memory Clock (MHz) | | |
| Max Junction / Hotspot Temp (°C) | | |
| Bit-Exact Parity Verified at Tuned Envelope? | *(Yes/No + hash)* | |

## 4. Target Model & Bottleneck Estimate

| Parameter | Value |
|---|---|
| Model & Parameter Count | |
| Layer Mix / Attention Type | *(e.g. Dense GQA, Hybrid SSM+GQA, MoE, MLA)* |
| Vocabulary Size | |
| Target Context Length(s) | |
| Minimum Weight Footprint @ 4 bpw (GiB) | |
| Remaining VRAM for KV Cache + Drafter (GiB) | |
| Arithmetic Intensity Knee (Ops/Byte) | |
