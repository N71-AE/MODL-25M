<div align="center">
  <img src="assets/modl_hero_banner.png" width="100%" alt="MODL - 25M — Modular, Offloaded, Dynamic, Looped Transformer"/>
</div>

## Overview

**MODL - 25M** is an open-weight English and Arabic, including Emirati dialect, research model that brings multiple AI architecture advancements together to study how well they work in combination: **looped transformer depth**, **flash-offloaded N-gram memory**, **dynamic half and full FFN width**, and **hot-swappable LoRA adapters**.

The base model has **25.8M active parameters** paired with **16.8M offloaded N-gram flash parameters**, totaling 42.5M parameters. Compact 3.05 MiB LoRA adapters attach on top of the untouched base for specialized tasks with **zero degradation to general capability**, and run natively in **Hugging Face `transformers`**, the **zero-dependency Pure-Rust Android harness and app** in this repository (`mobile/guardian_rs` and `mobile/android/modl_demo`), with weights hosted on Hugging Face at [huggingface.co/N71-AE/MODL-25M](https://huggingface.co/N71-AE/MODL-25M), and `llama.cpp` GGUF format using the `modl1` architecture.

---

## Benchmarks

### Base Model vs. Open Baselines

<div align="center">
  <img src="assets/modl_benchmarks.png" width="96%" alt="MODL - 25M Base Benchmarks vs Open Models"/>
</div>

All base checkpoints were evaluated under identical conditions using 0-shot `lm-evaluation-harness` and frozen 6-domain Bits-per-Byte across 150 unseen documents. **Bold** marks the best score in each row.

#### Public Zero-Shot Benchmarks

| Benchmark | MODL - 25M | Pythia 14M | Pythia 31M | Ettin 17M | Ettin 32M | DataDecide DCLM 20M | DataDecide Edu 20M | Ettin 68M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Active Parameters | 25.8M | 14.1M | 30.5M | 16.9M | 32.1M | 28.8M | 28.8M | 68.5M |
| Pretraining Tokens | 2.0B | 300B | 300B | 2T | 2T | 1.9B | 1.9B | 2T |
| PIQA &uarr; | 57.5 | 56.6 | 57.2 | 57.3 | 57.4 | 57.9 | 58.0 | **61.1** |
| ARC-Easy &uarr; | 41.8 | 34.1 | 36.7 | 32.3 | 33.2 | 38.6 | **44.6** | 35.9 |
| SciQ &uarr; | 62.6 | 50.1 | 60.1 | &mdash; | &mdash; | 56.8 | **64.7** | &mdash; |
| HellaSwag &uarr; | 27.4 | 26.3 | 27.2 | 26.6 | 28.4 | 26.3 | 27.0 | **31.9** |
| WinoGrande &uarr; | 50.9 | **51.8** | 48.6 | 48.5 | 51.5 | 50.4 | 50.9 | 50.7 |

#### Frozen Cross-Domain Bits-per-Byte

Lower is better. Measured across 150 unseen held-out documents spanning English, Code, Math, TechQA, Arabic MSA, and Emirati Dialect.

| Benchmark | MODL - 25M | Pythia 14M | Pythia 31M | Ettin 17M | Ettin 32M | DataDecide DCLM 20M | DataDecide Edu 20M | Ettin 68M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Active Parameters | 25.8M | 14.1M | 30.5M | 16.9M | 32.1M | 28.8M | 28.8M | 68.5M |
| Pretraining Tokens | 2.0B | 300B | 300B | 2T | 2T | 1.9B | 1.9B | 2T |
| 4-Domain EN/Tech BPB &darr; | **0.875** | 1.333 | 1.201 | 1.095 | 0.993 | 1.320 | 1.398 | 0.899 |
| Arabic MSA BPB &darr; | **0.675** | 1.545 | 1.446 | 1.572 | 1.482 | 1.859 | 1.915 | 1.375 |
| Emirati Dialect BPB &darr; | **1.209** | 1.819 | 1.782 | 1.793 | 1.734 | 1.981 | 2.045 | 1.677 |
| 6-Domain Avg BPB &darr; | **0.897** | 1.449 | 1.339 | 1.291 | 1.198 | 1.520 | 1.592 | 1.108 |

*Ettin checkpoints omit SciQ due to a known ModernBertDecoder scoring issue on long context passages. Pythia 14M and 31M full 300B endpoints were scored in `fp16` to avoid `bf16` precision drift.*

### Modular LoRA Specialists

Measured on held-out evaluation suites using the untouched base model plus each 3.05 MiB FP16 LoRA adapter with zero base drift. **Bold** marks the best score in each row.

| Held-Out Evaluation Suite | Full Q8_0 | Full Q4_0 | Lite 50% Q8_0 |
| :--- | :---: | :---: | :---: |
| Bilingual Phishing, F1 / FPR | **1.0000 / 0.0%** | **1.0000 / 0.0%** | **1.0000 / 0.0%** |
| Hard Emirati Scams, F1 / FPR | 0.9600 / 0.0% | **0.9764 / 0.0%** | 0.9600 / 0.0% |
| Adversarial Homoglyph Attacks, F1 / FPR | **1.0000 / 0.0%** | 0.9825 / 0.0% | **1.0000 / 0.0%** |
| Five-Class Message Filtering, Acc / Benign FP | **92.0% / 0** | **92.0% / 0** | **92.0% / 0** |
| Keyword vs. Context Conflict, Pair Acc | 73.5% | **74.0%** | 71.5% |
| Multi-Turn Social Engineering, 3-Way / Threat F1 | **72.9% / 0.9692** | **72.9% / 0.9692** | 72.9% / 0.9663 |
| 500-Message Stress Vault, Acc / F1 / FPR | 95.8% / 0.9569 / 1.6% | 94.8% / 0.9463 / 2.0% | **96.6% / 0.9654 / 1.6%** |
| 4-Class Intent Router, Acc | 92.0% | 89.2% | **92.4%** |
| 18-Class Settings Navigation, Stress / Hard Acc | **100.0% / 84.0%** | 99.5% / 82.1% | &mdash; |

### Desktop CPU Inference Speed

Measured with `llama-bench` on 4 threads of a desktop AMD Ryzen 9 7900X3D CPU with no GPU — these are desktop x86 CPU measurements, not mobile phone ARM CPU numbers.

| GGUF Variant | File Size | Active / Offloaded | Prompt `pp512` | Decode `tg128` |
| :--- | :---: | :---: | :---: | :---: |
| `modl-1-25m-q8_0.gguf` &middot; recommended | 60.0 MiB | ~28 MiB / 32 MiB mmap | 3,724 tok/s | 1,204 tok/s |
| `modl-1-25m-q4_0.gguf` | 53.8 MiB | ~22 MiB / 32 MiB mmap | 5,621 tok/s | 1,622 tok/s |
| `modl-1-25m-lite50-q8_0.gguf` | 54.6 MiB | ~23 MiB / 32 MiB mmap | 6,381 tok/s | 1,733 tok/s |
| `modl-1-25m-lite50-q4_0.gguf` | 50.9 MiB | ~19 MiB / 32 MiB mmap | **7,869 tok/s** | **1,944 tok/s** |

---

## Architecture

<div align="center">
  <img src="assets/modl_architecture.png" width="96%" alt="MODL - 25M Architecture"/>
</div>

| Property | Specification |
| :--- | :--- |
| Parameters | 25.76M active backbone + 16.78M flash-offloaded Engram tables, 42.54M total |
| Depth | 6 physical blocks: 1 entry + 4 shared looped 4&times; + 1 exit &rarr; 18 effective layers |
| Dimensions | `d_model = 384`, `d_ff = 1536` full or `768` lite, 6:2 GQA, RoPE, RMSNorm, SwiGLU |
| Offloaded Memory | Dual Flash Engram after entry and mid-loop, 2 &times; 8.39M hashed N-gram tables via lazy mmap or flash `pread` |
| Tokenizer | Custom 32,768-vocab English + Arabic Byte-Level BPE with tied embeddings |
| Context Length | 512 tokens with isolated per-loop KV caching |
| Formats & Runtimes | Safetensors for `transformers`, Pure-Rust `.gslm` / `.engram` / `.glora` for Android, GGUF for `llama.cpp` `modl1` |

---

## Limitations

- **Research proof of concept:** Built to study modular, offloaded, dynamic, looped architectures at 25.8M active scale — not intended as a commercial product or general-purpose assistant.
- **Natural 25M capacity ceiling:** Strong on bounded classification, dialectal filtering, and structured routing, while limited on broad factual trivia around 24% MMLU, multi-step reasoning, and long free-form generation.
- **Short context window:** Trained at a 512-token context length; inputs beyond 512 tokens are not supported.

---

## License & Citation

- **License:** [GNU GPL-3.0](LICENSE)

```bibtex
@misc{n71ae2026modl25m,
  title={MODL - 25M: Modular, Offloaded, Dynamic, Looped Transformer},
  author={{N71-AE}},
  year={2026},
  howpublished={\url{https://huggingface.co/N71-AE/MODL-25M}}
}
```

---

## Quickstart

### Hugging Face `transformers`

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "N71-AE/MODL-25M"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True).eval()

ids = torch.tensor([[1] + tok.encode("Photosynthesis is the process by which plants", add_special_tokens=False)])
out = model.generate(ids, max_new_tokens=32, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

Runtime research controls in `forward` and `generate`:
- `num_loops=6` — test-time loop depth scaling from 1 to 8; default is 4
- `matformer_width=0.5` — dynamic 50% Lite FFN width inside the same weights
- `use_engram=False` — causal ablation toggle for the offloaded flash memory tables
- `model.load_lora_adapter("adapters/shield_5class.safetensors")` — attach a task adapter in-place

### Pure-Rust Android Harness & App

Zero external crate dependencies (`mobile/guardian_rs`) and zero-Gradle Android build (`mobile/android/modl_demo`):

```bash
# Run Pure-Rust engine tests and build release CLI
cd mobile/guardian_rs
cargo test
cargo build --release
```

```powershell
# 1. Download the 7 Pure-Rust binary assets from Hugging Face
hf download N71-AE/MODL-25M --include "rust/*" --local-dir modl_25m_rust

# 2. Build & sign the Android APK (use -Abi arm64-v8a for physical phones or x86_64 for emulators)
.\mobile\android\modl_demo\build_apk.ps1 -ModelDir .\modl_25m_rust -Abi arm64-v8a
```

### `llama.cpp` Native GGUF and LoRA

Using a `llama.cpp` build with `modl1` architecture support:

```bash
# Base generation in recommended 8-bit precision with on-demand flash memory offload
./llama-cli -m gguf/modl-1-25m-q8_0.gguf --lazy-mode on -p "Photosynthesis is the process by which plants" -n 32

# Attach a modular LoRA specialist on top of the untouched base
./llama-cli -m gguf/modl-1-25m-q8_0.gguf --lazy-mode on --lora adapters/shield_5class.gguf -p "Message:\n...\nVerdict:" -n 1

# Research toggles: test-time loop depth and flash memory ablation
MODL1_NUM_LOOPS=6 ./llama-cli -m gguf/modl-1-25m-q8_0.gguf --lazy-mode on -p "..." -n 32
MODL1_ENGRAM=0    ./llama-cli -m gguf/modl-1-25m-q8_0.gguf --lazy-mode on -p "..." -n 32
```
