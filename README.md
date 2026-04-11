
# Fault Diagnosis on Edge Devices: CNN-KAN & MobileNetV3 (MAFAULDA Dataset)

Este repositório contém os modelos e scripts de inferência desenvolvidos para o diagnóstico de falhas em sistemas rotativos utilizando o dataset MAFAULDA. O foco principal é a implementação e otimização de redes neurais (CNN, KAN, Knowledge Distillation) para dispositivos de borda como a NVIDIA Jetson Nano.

### Estrutura do repositório

```text
├── data_samples/                    # Amostras para teste de inferência
│   ├── inputs/                      # Sinais de entrada (Tempo e Frequência)
│   │   ├── X_freq_test_CNN_KAN_KD_V3.npy
│   │   ├── X_freq_test_CNNKAN_V1.npy
│   │   ├── X_freq_test_CNNKAN_V2.npy
│   │   ├── X_freq_test_sample_CNN_Otimizada.npy
│   │   ├── X_freq_test_sample_MNV3_1D.npy
│   │   ├── X_test_sample.npy
│   │   ├── X_time_test_CNNKAN_KD_V3.npy
│   │   ├── X_time_test_CNNKAN_V1.npy
│   │   ├── X_time_test_CNNKAN_V2.npy
│   │   ├── X_time_test_sample_CNN_Otimizada.npy
│   │   └── X_time_test_sample_MNV3_1D.npy
│   └── labels/                      # Classes reais (Ground truth)
│       ├── y_test_CNNKAN_KD_V3.npy
│       ├── y_test_CNNKAN_V1.npy
│       ├── y_test_CNNKAN_V2.npy
│       ├── y_test_sample_CNN_Otimizada.npy
│       └── y_test_sample_MNV3_1D.npy
│
├── models/                          # Pesos dos modelos treinados
│   ├── cnn_kan_interpretability/    # CNN-KAN + SHAP & Grad-CAM (V1)
│   │   ├── model_CNN_KAN_MAFAULDA_V1.h5
│   │   └── model_CNN_KAN_MAFAULDA_V1.onnx
│   ├── cnn_kan_kd/                  # CNN-KAN + Knowledge Distillation (V3)
│   │   ├── model_CNN_KAN_Student_KD_MAFAULDA_V3.h5
│   │   ├── model_CNN_KAN_Student_KD_MAFAULDA_V3.onnx
│   │   └── model_CNN_KAN_Teacher_MAFAULDA_V3.h5
│   ├── cnn_optimized/               # Edge: CNN Otimizada V5
│   │   ├── model_edge_CNN_otimizada_V5.h5
│   │   └── model_edge_CNN_otimizada_V5.onnx
│   ├── cnn_original/                # Baseline: CNN Original v3
│   │   ├── modelo_CNN_original_v3.h5
│   │   └── modelo_CNN_original_v3.onnx
│   ├── mobilenet_v3_kan/            # MobileNetV3 + KAN (V2)
│   │   ├── model_CNN_KAN_MAFAULDA_V2.h5
│   │   └── model_CNN_KAN_MAFAULDA_V2.onnx
│   └── mobilenet_v3_standard/       # MobileNetV3Large (Jetson Friendly)
│       ├── model_MobileNetV3_1D_Jetson.h5
│       └── model_MobileNetV3_1D_Jetson.onnx
│
├── scripts/                         # Automação e inferência
│   └── inference_onnx.py            # Script principal de inferência (ONNX Runtime)
│
├── README.md                        # Esta documentação

```
## Compatibilidade de Modelos e Dados

Para garantir que a inferência funcione corretamente na Jetson Nano, utilize os pares de arquivos (Modelo + Input) conforme a tabela abaixo:

| Task / Modelo                  | Arquivo ONNX (em `./models`)               | Input Necessário (em `./data_samples/inputs`)                                      | Domínio   |
| :----------------------------- | :----------------------------------------- | :--------------------------------------------------------------------------------- | :-------- |
| **CNN Original**               | `modelo_CNN_original_v3.onnx`               | `X_test_sample.npy`                                                                | Tempo     |
| **CNN Otimizada (V5)**         | `model_edge_CNN_otimizada_V5.onnx`          | `X_time_test_sample_CNN_Otimizada.npy`                                             | Tempo     |
| **CNN-KAN Interpretável (V1)** | `model_CNN_KAN_MAFAULDA_V1.onnx`            | `X_time_test_CNNKAN_V1.npy` & `X_freq_test_CNNKAN_V1.npy`                           | Híbrido   |
| **CNN-KAN KD (Student V3)**    | `model_CNN_KAN_Student_KD_MAFAULDA_V3.onnx` | `X_time_test_CNNKAN_KD_V3.npy` & `X_freq_test_CNNKAN_KD_V3.npy`                     | Híbrido   |
| **MobileNetV3 Standard**       | `model_MobileNetV3_1D_Jetson.onnx`          | `X_time_test_sample_MNV3_1D.npy`                                                    | Tempo     |
| **MobileNetV3 + KAN (V2)**     | `model_CNN_KAN_MAFAULDA_V2.onnx`            | `X_time_test_CNNKAN_V2.npy` & `X_freq_test_CNNKAN_V2.npy`                           | Híbrido   |


## Compatibilidade de Modelos e Dados

* **Modelos .h5:** Os arquivos Keras (`.h5`) foram incluídos para referência de arquitetura ou fine-tuning futuro. Para testes de desempenho na Jetson, utilize **exclusivamente** as versões `.onnx`.
* **Normalização:** Todos os dados nos arquivos `.npy` já estão pré-processados e normalizados.
* **ONNX Runtime:** Para melhor performance na Jetson, o script `inference_onnx.py` utiliza o `CUDAExecutionProvider`.

## Como Usar o Script de Inferência

O script `inference_onnx.py` foi desenhado para simplificar os testes de desempenho na Jetson Nano. Ele possui um dicionário interno (`CONFIG_MAP`) que vincula automaticamente o modelo selecionado aos seus respectivos arquivos de entrada `.npy`. Isso garante que você nunca carregue dados incompatíveis na rede.

### Execução Básica

Para rodar o benchmark, execute o script a partir da raiz do projeto informando o modelo desejado através do argumento `--task`:

```bash
python scripts/inference_onnx.py --task <NOME_DA_TASK>
```
**Opções disponíveis para `--task`:**
* `cnn_original`
* `cnn_optimized`
* `cnn_kan_kd`
* `cnn_kan_interpretability`
* `mobilenet_v3_standard`
* `mobilenet_v3_kan`

**Exemplo prático:**
```bash
python scripts/inference_onnx.py --task cnn_kan_kd
```
Configuração Avançada (Ajuste de Iterações)
Por padrão, o script realiza 10 inferências de "aquecimento" (warm-up da GPU) e então mede a latência média utilizando 50 inferências contínuas. Se você precisar de uma amostragem maior ou menor para o seu teste, utilize o argumento --runs:

```bash
python scripts/inference_onnx.py --task cnn_optimized --runs 100
```

### Saída Esperada no Terminal

Ao final da execução, o script exibirá se a aceleração via hardware (CUDAExecutionProvider) foi ativada com sucesso e fornecerá um relatório limpo com os dados prontos para as suas tabelas de resultados:

```text
========================================
RESULTADOS DO BENCHMARK
========================================
Modelo:       model_CNN_KAN_Student_KD_MAFAULDA_V3.onnx
Latência:     X.XX ms por amostra
Throughput:   XXX.XX FPS
Predição Bruta (Última run): [ ... ]
========================================