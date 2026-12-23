# TinyML Guitar Technique Classifier

A small 1D CNN for recognizing guitar plucking techniques on an STM32F103C8. I started this project for my Embedded Systems course to see how model quantization and pruning affect classification accuracy, inference time and memory usage on a resource-constrained microcontroller.

The current implementation runs in the Keil µVision simulator, not on a physical STM32 board.

## Project overview

The classifier distinguishes three techniques:

- **PK (picked):** normal picking with a guitar pick.
- **MU (muted):** palm-muted picking.
- **FS (fingerstyle):** plucking with the fingers.

Target: STM32F103C8 (ARM Cortex-M3, 64 KiB Flash, 20 KiB SRAM, no hardware FPU).

Python/PyTorch handles data preparation, training, quantization and pruning. Inference is implemented directly in C, without a neural-network runtime.

```mermaid
flowchart TB

    subgraph P1["Data preparation & model training"]
        direction LR
        A["WAV + XML<br/>annotations"] --> B["Onset detection<br/>and preprocessing"]
        B --> C["512-sample<br/>audio segments"]
        C --> D["1D CNN<br/>training"]
    end

    subgraph P2["Model optimization & STM32 deployment"]
        direction LR
        E["Quantization<br/>and pruning"] --> F["Export<br/>C headers"]
        F --> G["Keil STM32<br/>simulation"]
        G --> H["TIM2 timing and<br/>USART1 output"]
    end

    P1 --> P2
```

## Dataset and preprocessing

The audio comes from the IDMT-SMT-Guitar V2 dataset (dataset 2), published by Fraunhofer IDMT. I used the XML annotations and a two-stage onset alignment method based on short-time RMS amplitude. A second detection pass recovered 244 valid notes that were originally rejected.

Each input contains 512 mono samples at 8 kHz (64 ms), including 8 ms before the estimated attack. The preprocessing uses polyphase resampling and per-segment peak normalization with a capped gain.

| Split | PK | MU | FS | Total |
|---|---:|---:|---:|---:|
| Training | 318 | 363 | 296 | 977 |
| Validation | 61 | 72 | 98 | 231 |
| Test | 50 | 80 | 51 | 181 |
| Total | 429 | 515 | 445 | 1,389 |

Splits are grouped by guitar lick rather than randomly mixing segments from the same lick. Lick 11 is excluded. The onset refinement was first reviewed on the training split, then applied to the other splits.

## CNN architecture

The original CNN used global average pooling and achieved 58.87% validation accuracy. Replacing it with temporal average pooling (three regions) increased validation accuracy to 76.19%, retaining some information about the attack and decay of a note.

| Layer | Configuration | Output shape (excluding batch) |
|---|---|---|
| Input | Raw normalized waveform | 1 × 512 |
| Conv1 + ReLU | 8 filters, kernel 9, stride 4 | 8 × 126 |
| Max pooling | Kernel 2, stride 2 | 8 × 63 |
| Conv2 + ReLU | 12 filters, kernel 5, stride 2 | 12 × 30 |
| Temporal average pooling | 3 regions | 12 × 3 |
| Flatten + linear | 36 features, 3 classes | 3 |

The temporal CNN has **683 trainable parameters** (660 weights and 23 biases) and **23,580 MAC operations** per inference, excluding pooling, activation and bias operations.

## Model optimization and results

- Post-training symmetric INT8 quantization, with training-set activation calibration, INT8 weights and activations, INT32 biases and accumulators, and Q24 fixed-point requantization.
- Global magnitude-based pruning of 50% of the weights, followed by masked fine-tuning.
- Four variants compared using the same held-out test split.

| Model | Validation accuracy | Test accuracy | Test macro F1 | Parameter payload (B) | Flash (B) | Allocated SRAM (B) | Mean simulated inference (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 – FP32 | 76.19% | 76.80% | 0.7350 | 2,732 | 14,492 | 9,408 | 42.66 |
| M2 – INT8 | 75.76% | 76.24% | 0.7281 | 764 | 7,108 | 3,656 | 19.26 |
| M3 – Pruned FP32 | 76.19% | 77.35% | 0.7414 | 2,732 | 14,492 | 9,408 | 40.49 |
| M4 – Pruned INT8 | 74.03% | 76.24% | 0.7284 | 764 | 7,108 | 3,656 | 19.26 |

Quantization reduced parameter payload by roughly 72% and gave a 2.22× speedup in the simulator, with a test accuracy decrease of 0.55 percentage points. Pruning alone did not reduce allocated memory because the C implementation still uses dense arrays and loops.

Parameter payload counts weights and biases, not the quantization multipliers, test samples or runtime buffers. Flash and SRAM figures refer to the benchmark firmware. Latency measures inference only, using simulated target time, not PC wall-clock time or real hardware timing.

![Accuracy versus latency](Results/Final/accuracy_latency_tradeoff.png)

![Firmware memory comparison](Results/Final/memory_comparison.png)

See [the original benchmark comparison](Results/Final/final_comparison.csv) for the full recorded results.

## Repository structure

```text
TinyML_Guitar/
├── Scripts/                      # Python pipeline
├── Keil_Project/
│   ├── TinyML_Deployment/        # Keil project and active main.c
│   └── Source_Variants/          # FP32, INT8, benchmark and demo C files
├── Results/                      # Selected aggregate plots and metrics
├── README.md
├── requirements.txt
└── .gitignore
```

The dataset, generated checkpoints and exported C headers are kept locally and recreated by the scripts.

## Reproduce the project

### 1. Set up Python

Run the commands from the repository root in PowerShell. Use Python 3.13, as in the original project, or a compatible Python version supported by the installed PyTorch release. A CPU installation is sufficient.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The commands below use the environment's Python directly, so PowerShell activation is not required. Dependencies are not locked to exact versions, results may vary between environments.

### 2. Obtain and prepare the dataset

Download IDMT-SMT-Guitar V2 from Fraunhofer IDMT under its applicable dataset terms. Extract it to:

```text
Dataset/IDMT-SMT-GUITAR_V2/dataset2/
```

Inspect and align the notes:

```powershell
.\.venv\Scripts\python.exe Scripts/inspect_guitar_audio.py Dataset/IDMT-SMT-GUITAR_V2
.\.venv\Scripts\python.exe Scripts/audit_all_guitar_onsets.py Dataset/IDMT-SMT-GUITAR_V2
.\.venv\Scripts\python.exe Scripts/refine_onsets.py
```

Review the recovered training examples in `Results/refined_onsets/train_review/plots/`, then apply the refinement and export the finalized dataset:

```powershell
.\.venv\Scripts\python.exe Scripts/refine_onsets.py --apply
.\.venv\Scripts\python.exe Scripts/finalize_dataset.py Dataset/IDMT-SMT-GUITAR_V2 Results/refined_onsets/all/onset_audit_refined.csv
.\.venv\Scripts\python.exe Scripts/data_loader.py
```

### 3. Train and optimize the CNN

```powershell
.\.venv\Scripts\python.exe Scripts/train.py
.\.venv\Scripts\python.exe Scripts/evaluate.py
.\.venv\Scripts\python.exe Scripts/train_temporal.py
.\.venv\Scripts\python.exe Scripts/evaluate_temporal.py
.\.venv\Scripts\python.exe Scripts/quantize.py
.\.venv\Scripts\python.exe Scripts/prune.py
.\.venv\Scripts\python.exe Scripts/quantize.py --model Models/temporal_pruned.pth --model-out Models/temporal_pruned_int8.npz --out Results/Combined
.\.venv\Scripts\python.exe Scripts/evaluate_test.py
```

Training uses Adam, cross-entropy, batch size 32, seed 42 and validation macro F1 for checkpoint selection. The test set is reserved for final evaluation.

### 4. Export and simulate on STM32

```powershell
.\.venv\Scripts\python.exe Scripts/export_to_c.py
```

This creates `Keil_Project/Generated/M1/` through `M4/`, each with `model_weights.h` and `test_samples.h`. The latter contains three validation examples for checking the C implementation against Python reference outputs.

1. Open `Keil_Project/TinyML_Deployment/tinyML.uvprojx` in Keil µVision.
2. Install the required device packs (the original project uses Keil STM32F1xx_DFP 2.4.1 and ARM CMSIS 6.3.0). Restore the Device:Startup and CMSIS:CORE components in Manage Run-Time Environment if needed.
3. Under Options for Target → C/C++ (AC6), select the include path for the desired variant, e.g. `..\Generated\M2`. The original project uses the M2 path.
4. For verification, use the INT8 `main.c` with M2 or M4, or copy the FP32 verification source from `Source_Variants` over the active `main.c` for M1 or M3. Back up the current file first.
5. For timing and serial output, copy `Source_Variants/main_demo.c` over the active `main.c`. It supports both FP32 and INT8 via the selected generated headers. Only compile one entry point at a time.
6. Select **Use Simulator** in the Debug settings, rebuild, start debugging and run. For the demonstration, open View → Serial Windows → UART #1 to see the USART1 output.

The demo validates the three reference examples and uses TIM2 to measure inference time over 102 runs. USART1 prints results outside the timed section. ADC1 was tested separately as preparation for a future live audio input.

The plots in `Results/Final` are generated by `Scripts/plot_final_results.py`, which includes the original simulator timing and memory measurements as constants. If you repeat the benchmark, update those constants before regenerating the final comparison, the script does not measure the MCU itself.

## Limitations and next steps

- Inference uses preprocessed audio segments, not live ADC acquisition.
- Simulator results do not establish hardware latency, noise tolerance, power consumption or continuous real-time performance.
- The dataset is relatively small, and more varied recordings are needed to evaluate generalization.

I plan to test the pipeline on a physical STM32 board, integrate timer-triggered audio sampling and DMA, explore different audio preprocessing methods and CNN architectures, and expand the dataset.

## Attribution

Project by Mahtan Imad. Dataset: IDMT-SMT-Guitar V2, Fraunhofer IDMT. Obtain the dataset separately and follow its terms. This repository does not redistribute the source audio, annotations, processed segments, or dataset-derived model artifacts.

