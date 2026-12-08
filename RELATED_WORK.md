# Related Work — foundations in quantization, attention and speculative decoding

This project stands directly on open-source implementations and published research from the community:

- **Inference Runtime & Format Foundations:** [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (GGUF metadata conventions, Qwen3.5/GDN tensor mapping layouts, speculative decoding harnesses) and AMD ROCm / HIP (`hipcc`, `gfx1030` `sdot4`/`v_dot8` and `fdot2` intrinsics).
- **Target Models & Drafters:** [`RadixArk/DaisyRose-27B`](https://huggingface.co/RadixArk/DaisyRose-27B), `Qwen/Qwen3.8-27B`, [`Obit-Mallard-1.0-27B`](https://huggingface.co/obitresearch/Obit-Mallard-1.0-27B), and [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2).
- **Hybrid Linear + Full Attention (Gated DeltaNet + GQA):** Yang et al., *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2024).
- **Post-Training Quantization & Rotations:**
  - Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (ICLR 2023).
  - Ashkboos et al., *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* (2024) — basis for our `H_1024` Walsh-Hadamard `lm_head` rotation (`W4_H1024`).
  - Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* (ICML 2023) — evaluated and falsified at fixed `alpha=0.5` on GDN+GQA in favor of `nosq_gptq`.
- **Attention & KV Compression:**
  - Dao et al., *FlashAttention / FlashAttention-2* (2022–2023).
  - DeepSeek-AI, *DeepSeek-V2: Multi-Head Latent Attention (MLA)* (2024) — compressed latent KV used by `mallard` and `vnext`.
- **Speculative Decoding & Non-Parametric Drafting:**
  - Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* (ICML 2023); Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling* (2023).
  - *DFlash* / *EAGLE-3* / *Native MTP* drafting architectures and *SAM* suffix-automaton n-gram matching (inspired by Prompt Lookup Decoding / SAM-Decoding).
- **Evaluation Benchmarks:** OpenAI *HumanEval* (`openai/openai_humaneval`), AllenAI *IFBench* (`allenai/IFBench`), Zellers et al. *HellaSwag*, and Rein et al. *GPQA Diamond* (`Idavidrein/gpqa` / `fingertap/GPQA-Diamond`).
