# Fault Diagnosis on Edge Devices: CNN-KAN & MobileNetV3 (MAFAULDA Dataset)

Este repositório contém os modelos, scripts e resultados do benchmark de redes neurais para diagnóstico de falhas em sistemas rotativos no dataset **MAFAULDA** (18 classes), com foco em deployment na **NVIDIA Jetson Orin Nano Super (8 GB, 67 TOPS)**.

O projeto mede empiricamente o trade-off entre **latência, acurácia, energia e tamanho** de seis arquiteturas (CNN baseline, CNN otimizada para edge, CNN-KAN interpretável, CNN-KAN com Knowledge Distillation, MobileNetV3 e MobileNetV3-KAN) sob sete configurações de execução (FP32 CPU/CUDA, FP16 CUDA, FP16 TensorRT, INT8 TensorRT, e engines `.engine` standalone em FP16/INT8).

## Estrutura do repositório

```text
BRACIS-2026/
├── data_samples/                         # Dados de teste (1000 amostras, 18 classes)
│   ├── inputs/                           # Sinais de entrada (tempo + frequência)
│   └── labels/                           # Ground truth
│
├── models/                               # Pesos por arquitetura (ONNX FP32 + variantes quantizadas)
│   ├── cnn_original/                     # Baseline (CNN puro, domínio tempo)
│   ├── cnn_optimized/                    # Edge: CNN Otimizada V5
│   ├── cnn_kan_interpretability/         # CNN-KAN com SHAP/Grad-CAM (V1)
│   ├── cnn_kan_kd/                       # CNN-KAN + Knowledge Distillation (V3)
│   ├── mobilenet_v3_standard/            # MobileNetV3Large 1D (Jetson)
│   └── mobilenet_v3_kan/                 # MobileNetV3 + KAN (V2)
│   # Cada subpasta contém: <modelo>.onnx (FP32), <modelo>_fp16.onnx,
│   # <modelo>_int8.onnx (PTQ), <modelo>_fp16.engine, <modelo>_int8.engine
│
├── scripts/                              # Pipeline de benchmark
│   ├── bench_lib.py                      # CONFIG_MAP central (modelos × inputs × labels)
│   ├── bench_metrics.py                  # tegrastats parser + estatísticas de latência
│   ├── bench_plots.py                    # Plots por config (latência, energia, confusão)
│   ├── quantize_models.py                # PTQ FP16 + INT8 (Conv-only, exclui SE blocks)
│   ├── build_trt_engines.py              # Compilação de engines TensorRT via trtexec
│   ├── benchmark_full.py                 # Orquestrador: 6 modelos × 7 configs com tegrastats
│   ├── compute_macs.py                   # MACs/FLOPs manual (Conv + MatMul + Gemm)
│   ├── make_summary_plots.py             # Plots consolidados (Pareto, eficiência, power sweep)
│   └── inference_onnx.py                 # Modo simples (1 modelo, 1 provider) — legado
│
├── benchmark_results/                    # Output completo do benchmark
│   ├── _summary/                         # Plots + tabelas consolidadas (10 arquivos)
│   ├── _power_sweep/                     # 15W / 25W / MAXN_SUPER (3 modos × 6 modelos)
│   └── <task>/<config>/                  # 1 pasta por (modelo, config) com:
│                                         #   metrics.json, metrics.csv,
│                                         #   latencies_raw.npy, predictions.npy,
│                                         #   tegrastats.log,
│                                         #   latency_distribution.png, latency_timeseries.png,
│                                         #   power_profile.png, confusion_matrix.png,
│                                         #   per_class_accuracy.png
│
├── trt_cache/                            # Cache de engines TensorRT do ORT TRT EP (regenerado)
├── README.md
└── .gitignore
```

## Arquiteturas avaliadas

| Família       | Modelo                          | Domínio    | Características                                  |
| :------------ | :------------------------------ | :--------- | :----------------------------------------------- |
| `baseline`    | CNN Original V3                 | Tempo      | CNN simples, baseline de comparação              |
| `edge`        | CNN Otimizada V5                | Híbrido    | CNN compacta otimizada para edge                 |
| `kan`         | CNN-KAN V1 (interpretável)      | Híbrido    | KAN para interpretabilidade (SHAP/Grad-CAM)      |
| `kan`         | CNN-KAN Student V3 (KD)         | Híbrido    | Comprimido via Knowledge Distillation            |
| `mobilenet`   | MobileNetV3Large 1D             | Híbrido    | MobileNetV3 adaptado para sinais 1D              |
| `mobilenet`   | MobileNetV3 + KAN V2            | Híbrido    | MobileNetV3 com camada KAN no topo               |

## Compatibilidade Modelos × Inputs

| Task                          | ONNX FP32 (`./models`)                       | Inputs (`./data_samples/inputs`)                                                  | Labels                                          | Domínio  |
| :---------------------------- | :------------------------------------------- | :-------------------------------------------------------------------------------- | :---------------------------------------------- | :------- |
| `cnn_original`                | `modelo_CNN_original_v3.onnx`                | `X_test_sample.npy`                                                                | _(sem labels disponíveis)_                       | Tempo    |
| `cnn_optimized`               | `model_edge_CNN_otimizada_V5.onnx`           | `X_time_test_sample_CNN_Otimizada.npy` + `X_freq_test_sample_CNN_Otimizada.npy`    | `y_test_sample_CNN_Otimizada.npy`                | Híbrido  |
| `cnn_kan_interpretability`    | `model_CNN_KAN_MAFAULDA_V1.onnx`             | `X_time_test_CNNKAN_V1.npy` + `X_freq_test_CNNKAN_V1.npy`                          | `y_test_CNNKAN_V1.npy`                           | Híbrido  |
| `cnn_kan_kd`                  | `model_CNN_KAN_Student_KD_MAFAULDA_V3.onnx`  | `X_time_test_CNNKAN_KD_V3.npy` + `X_freq_test_CNNKAN_KD_V3.npy`                    | `y_test_CNNKAN_KD_V3.npy`                        | Híbrido  |
| `mobilenet_v3_standard`       | `model_MobileNetV3_1D_Jetson.onnx`           | `X_time_test_sample_MNV3_1D.npy` + `X_freq_test_sample_MNV3_1D.npy`                | `y_test_sample_MNV3_1D.npy`                      | Híbrido  |
| `mobilenet_v3_kan`            | `model_CNN_KAN_MAFAULDA_V2.onnx`             | `X_time_test_CNNKAN_V2.npy` + `X_freq_test_CNNKAN_V2.npy`                          | `y_test_CNNKAN_V2.npy`                           | Híbrido  |

* Os arquivos `.h5` (Keras) são mantidos apenas para referência de arquitetura ou fine-tuning futuro; o pipeline de benchmark usa **exclusivamente** as variantes ONNX.
* Os dados nos `.npy` já estão pré-processados e normalizados.

## Setup na Jetson Orin Nano Super

Hardware-alvo: NVIDIA Jetson Orin Nano Super 8 GB, 67 TOPS, JetPack 6.x (Ubuntu 22.04, CUDA 12.6, TensorRT 10.3.0). Modo de potência: `MAXN_SUPER` recomendado.

```bash
# 1) ONNX Runtime GPU compilado para JP6 (TRT 10 + CUDA 12)
python3 -m pip install --user --upgrade pip wheel setuptools
python3 -m pip install --user 'onnxruntime-gpu' \
    --extra-index-url https://pypi.jetson-ai-lab.io/jp6/cu126

# 2) Demais dependências (Python)
python3 -m pip install --user 'numpy>=1.26,<2' 'onnx>=1.16' \
    'onnxconverter-common>=1.14' 'polygraphy>=0.49' \
    'scikit-learn>=1.3' 'seaborn>=0.13' 'pandas>=2.0' \
    'psutil>=5.9' 'tqdm>=4.66' 'tabulate'

# 3) PATH (adiciona ~/.local/bin e trtexec)
echo 'export PATH=$HOME/.local/bin:/usr/src/tensorrt/bin:$PATH' >> ~/.bashrc
source ~/.bashrc

# 4) Verificações
python3 -c "import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())"
trtexec --help | head -1
tegrastats --interval 500   # Ctrl+C
```

> NumPy precisa ficar fixado em `<2` para conviver com o SciPy do sistema (Ubuntu 22.04 traz SciPy 1.7).

## Pipeline de benchmark — fluxo completo

O pipeline assume que você está dentro do diretório raiz do projeto na Jetson.

### 1. Quantização (gera variantes FP16 e INT8 ONNX)

```bash
python3 scripts/quantize_models.py --task all --n-calib 200
```

* **FP16:** conversão de pesos via `onnxconverter_common.float16` (preserva o grafo).
* **INT8:** PTQ estática com `quantize_static` (calibração `MinMax` em 200 amostras).
  * Saída no formato **QDQ** para compatibilidade com TensorRT.
  * Por padrão, somente operadores `Conv`/`ConvTranspose` são quantizados (`--no-conv-only` desliga). Conv responde por 89-100% dos MACs em todos os modelos.
  * Squeeze-Excite blocks são excluídos (`--no-exclude-se` desliga). Necessário porque o exporter TF→ONNX cria QDQ inválido nas FCs do SE para TensorRT 10.3.

### 2. Compilação dos engines TensorRT

```bash
python3 scripts/build_trt_engines.py --task all
```

* Para cada modelo, gera `<modelo>_fp16.engine` (a partir do FP32 + `--fp16`) e `<modelo>_int8.engine` (a partir do `_int8.onnx` + `--int8 --fp16`).
* Usa `trtexec` em `/usr/src/tensorrt/bin/`. Workspace de 2 GB.
* Detecta automaticamente se o modelo é estático ou dinâmico para passar (ou não) `--minShapes/--optShapes/--maxShapes`.

### 3. Benchmark completo

```bash
python3 scripts/benchmark_full.py --task all --runs 100 --warmup 20
```

Para cada (modelo × config) ele coleta, em uma pasta dedicada `benchmark_results/<task>/<config>/`:

| Categoria       | Métricas coletadas                                                                                                          |
| :-------------- | :-------------------------------------------------------------------------------------------------------------------------- |
| **Latência**    | mean, std, min, max, P50, P90, P95, P99, P99.9, jitter (P99−P50), cold-start                                                |
| **Throughput**  | FPS (1000 / latency_mean)                                                                                                   |
| **Acurácia**    | Top-1, Top-3, F1 macro/weighted, Precision, Recall, per-class, confusion matrix                                            |
| **Recursos**    | CPU% (média/peak), RAM (MB), GPU% (GR3D_FREQ), temperaturas (cpu/gpu/tj/soc)                                                |
| **Energia**     | VDD_IN mean/peak/p95 (mW), energia por inferência (mJ), FPS/Watt — via `tegrastats` em background a 100 ms                  |
| **Modelo**      | tamanho em disco (MB), nº de parâmetros, opset, dtype dominante, MACs/FLOPs (após `compute_macs.py`)                        |

Configurações executadas por modelo (`RUN_CONFIGS` em `bench_lib.py`):

| Nome              | Backend     | Precisão | Provider                                |
| :---------------- | :---------- | :------- | :-------------------------------------- |
| `fp32_cpu`        | ORT         | FP32     | CPUExecutionProvider                    |
| `fp32_cuda`       | ORT         | FP32     | CUDAExecutionProvider                   |
| `fp16_cuda`       | ORT         | FP16     | CUDAExecutionProvider (ONNX FP16)       |
| `fp16_trt`        | ORT         | FP16     | TensorrtExecutionProvider               |
| `int8_trt`        | ORT         | INT8     | TensorrtExecutionProvider (ONNX QDQ)    |
| `trt_engine_fp16` | TRT engine  | FP16     | `.engine` standalone via polygraphy     |
| `trt_engine_int8` | TRT engine  | INT8     | `.engine` standalone via polygraphy     |

Flags úteis:

* `--resume` — pula configs com `metrics.json` (status `ok`) já presentes.
* `--configs fp16_trt,int8_trt` — limita o conjunto de configs.
* `--task cnn_optimized` — limita a um modelo.
* `--no-skip-blacklist` — força executar pares marcados como incompatíveis.

### 4. Cálculo de MACs/FLOPs

```bash
python3 scripts/compute_macs.py
```

Calcula MACs por implementação manual (Conv 1D/2D, MatMul, Gemm; opcional Mul/Add) com base em `onnx.shape_inference`. Atualiza todos os `metrics.json` existentes e gera `_summary/model_complexity.csv`.

### 5. Sumário consolidado e plots

```bash
python3 scripts/make_summary_plots.py
```

Gera, em `benchmark_results/_summary/`:

* `consolidated.csv` / `consolidated.json` — todas as runs em uma tabela única.
* `model_complexity.csv` — MACs/FLOPs por variante.
* `summary_table.md` — tabela markdown pronta para colar no paper.
* `pareto_latency_accuracy.png`, `pareto_energy_accuracy.png`
* `efficiency_fps_per_watt.png`, `quantization_impact.png`, `size_vs_accuracy.png`
* `latency_by_config.png`, `power_by_config.png`
* `power_sweep.csv`, `power_sweep_fps.png`, `power_sweep_energy.png` _(se rodou o sweep)_

## Resultados consolidados

Todos os números abaixo foram medidos em Jetson Orin Nano Super 8 GB no modo `MAXN_SUPER`, com 100 inferências por config (warmup 20) e acurácia avaliada nas 1000 amostras de teste.

### Top performers (provider `fp16_trt`, vencedor consistente)

| Modelo                          | Latência (ms) | FPS    | Acurácia Top-1 | FPS/Watt | Tamanho (MB) |
| :------------------------------ | ------------: | -----: | -------------: | -------: | -----------: |
| `cnn_original`                  | **1.12**      | **896** | _(sem labels)_ | **164.5** | 4.27        |
| `cnn_optimized`                 | 1.17          | 851    | 93.7 %         | 136.1    | 0.78         |
| `cnn_kan_interpretability`      | 3.34          | 300    | 97.6 %         | 52.8     | 4.18         |
| `cnn_kan_kd`                    | 3.47          | 288    | 94.7 %         | 51.6     | 1.47         |
| `mobilenet_v3_kan`              | 3.32          | 301    | 97.2 %         | 52.7     | 4.15         |
| `mobilenet_v3_standard`         | 3.81          | 263    | **99.6 %**     | 46.8     | 3.97         |

### Complexidade computacional (MACs)

| Modelo                          | Parâmetros | MACs (M) | Op dominante |
| :------------------------------ | ---------: | -------: | :----------- |
| `cnn_original`                  | 2.13 M     | 21.5     | Conv (89%)   |
| `cnn_optimized`                 | 0.19 M     | 157.3    | Conv (100%)  |
| `cnn_kan_interpretability`      | 1.02 M     | 65.2     | Conv (96%)   |
| `cnn_kan_kd`                    | 0.66 M     | 42.1     | Conv (95%)   |
| `mobilenet_v3_standard`         | 0.97 M     | 130.4    | Conv (96%)   |
| `mobilenet_v3_kan`              | 1.01 M     | 65.7     | Conv (96%)   |

> Observação: o número de **MACs não correlaciona diretamente com latência** na Jetson. `cnn_optimized` tem ~7× mais MACs que `cnn_original` (157 M vs 21 M) e ainda assim apresenta latência muito próxima — diferença explicada pelo padrão de paralelismo e tamanho dos kernels.

### Impacto da quantização INT8 (PTQ MinMax, Conv-only)

| Modelo                          | Acurácia FP32 | Acurácia INT8 | Δ (pp)    |
| :------------------------------ | ------------: | ------------: | --------: |
| `cnn_optimized`                 | 93.7 %        | 81.1 %        | -12.6     |
| `cnn_kan_interpretability`      | 97.6 %        | 78.6 %        | -19.0     |
| `cnn_kan_kd`                    | 94.7 %        | 41.2 %        | -53.5     |
| `mobilenet_v3_kan`              | 97.2 %        | 50.2 %        | -47.0     |
| `mobilenet_v3_standard`         | 99.6 %        | **12.4 %**    | **-87.2** |

> **PTQ INT8 simples não é suficiente** para arquiteturas baseadas em MobileNetV3/KAN com Squeeze-Excite. A degradação severa do MobileNetV3 standard sugere a necessidade de **calibração entropy/percentile** ou **Quantization-Aware Training (QAT)** em trabalhos futuros.

### Power modes sweep (`fp16_trt`, 6 modelos × 3 modos)

Os arquivos completos estão em `benchmark_results/_power_sweep/<modo>/<task>/fp16_trt/` e os gráficos consolidados em `_summary/power_sweep_fps.png` e `_summary/power_sweep_energy.png`.

| Modo `nvpmodel`     | Cap de potência | Uso recomendado                                   |
| :------------------ | :-------------- | :------------------------------------------------ |
| `0` (15W)           | 15 W            | Eficiência energética                             |
| `1` (25W)           | 25 W            | Balanceado (default)                              |
| `2` (MAXN_SUPER)    | sem cap         | Máxima performance — usado nas tabelas acima      |

### Tabela completa

A tabela com todas as 40 runs (37 ok + 3 erros documentados) está em [`benchmark_results/_summary/summary_table.md`](benchmark_results/_summary/summary_table.md).

## Limitações e incompatibilidades conhecidas

Alguns pares (modelo × config) foram excluídos do benchmark final por incompatibilidade na pilha (ORT 1.23 + TensorRT 10.3 + ONNX exportado de TensorFlow). Estão documentados em `SKIP_PAIRS` em `scripts/benchmark_full.py`:

* **`*kan*` × `fp16_cuda` (3 pares)** — o exporter TF coloca um nó `Cast` (FP32→FP32) no `kan_hidden`. Após a conversão FP16 dos pesos, esse `Cast` produz FP16 mas é declarado FP32 no grafo, e o ORT CUDA EP recusa o modelo com `Type Error`. **FP16 via TRT EP funciona normalmente** porque o TRT recompila o grafo. Não é um problema do KAN em si — é específico desse caminho de export.

Outras limitações sem skip (rodam mas com qualidade reduzida):

* `cnn_original` e `cnn_kan_kd` foram exportados em **FP16 nativo** pelo TF. Por isso `fp16_cuda` cai no ONNX original (não há diferença para `fp32_cuda` em termos de pesos), e a acurácia do `cnn_original` não é reportada (não há `y_test_sample.npy` correspondente).

## Reprodução completa

```bash
# Na Jetson, dentro de ~/BRACIS-2026/
sudo nvpmodel -m 2          # MAXN_SUPER
sudo jetson_clocks          # opcional, mantém clocks no máximo

python3 scripts/quantize_models.py     --task all --n-calib 200
python3 scripts/build_trt_engines.py   --task all
python3 scripts/benchmark_full.py      --task all --runs 100 --warmup 20
python3 scripts/compute_macs.py
python3 scripts/make_summary_plots.py
```

Tempo total estimado em uma Jetson Orin Nano Super: ~50 min (15 min de quantização + builds, ~20 min benchmark, ~5 min summary).

## Modo simples (legado): `inference_onnx.py`

Para uma única medição rápida (1 modelo, 1 provider, latência apenas), o script original continua disponível:

```bash
python3 scripts/inference_onnx.py --task cnn_optimized --runs 100 --provider auto
```

Esse script foi mantido para compatibilidade — para qualquer análise comparativa, use o pipeline novo.
