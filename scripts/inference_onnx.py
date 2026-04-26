"""
Benchmark de inferência ONNX — Jetson Orin Nano Super
Dataset: MAFAULDA (18 classes de falha em sistemas rotativos)

Uso básico:
    python scripts/inference_onnx.py --task all --accuracy --csv resultados.csv
    python scripts/inference_onnx.py --task cnn_kan_kd --runs 200 --provider trt
"""

import onnxruntime as ort
import numpy as np
import time
import argparse
import os
import csv
import sys
from pathlib import Path

# Raiz do repositório (funciona independente de onde o script é chamado)
ROOT = Path(__file__).resolve().parent.parent

# ==========================================
# MAPEAMENTO DE MODELOS, DADOS E LABELS
# ==========================================
CONFIG_MAP = {
    "cnn_original": {
        "model":   "models/cnn_original/modelo_CNN_original_v3.onnx",
        "input_1": "data_samples/inputs/X_test_sample.npy",
        "input_2": None,
        "labels":  None,
    },
    "cnn_optimized": {
        "model":   "models/cnn_optimized/model_edge_CNN_otimizada_V5.onnx",
        "input_1": "data_samples/inputs/X_time_test_sample_CNN_Otimizada.npy",
        "input_2": "data_samples/inputs/X_freq_test_sample_CNN_Otimizada.npy",
        "labels":  "data_samples/labels/y_test_sample_CNN_Otimizada.npy",
    },
    "cnn_kan_interpretability": {
        "model":   "models/cnn_kan_interpretability/model_CNN_KAN_MAFAULDA_V1.onnx",
        "input_1": "data_samples/inputs/X_time_test_CNNKAN_V1.npy",
        "input_2": "data_samples/inputs/X_freq_test_CNNKAN_V1.npy",
        "labels":  "data_samples/labels/y_test_CNNKAN_V1.npy",
    },
    "cnn_kan_kd": {
        "model":   "models/cnn_kan_kd/model_CNN_KAN_Student_KD_MAFAULDA_V3.onnx",
        "input_1": "data_samples/inputs/X_time_test_CNNKAN_KD_V3.npy",
        "input_2": "data_samples/inputs/X_freq_test_CNNKAN_KD_V3.npy",
        "labels":  "data_samples/labels/y_test_CNNKAN_KD_V3.npy",
    },
    "mobilenet_v3_standard": {
        "model":   "models/mobilenet_v3_standard/model_MobileNetV3_1D_Jetson.onnx",
        "input_1": "data_samples/inputs/X_time_test_sample_MNV3_1D.npy",
        "input_2": "data_samples/inputs/X_freq_test_sample_MNV3_1D.npy",
        "labels":  "data_samples/labels/y_test_sample_MNV3_1D.npy",
    },
    "mobilenet_v3_kan": {
        "model":   "models/mobilenet_v3_kan/model_CNN_KAN_MAFAULDA_V2.onnx",
        "input_1": "data_samples/inputs/X_time_test_CNNKAN_V2.npy",
        "input_2": "data_samples/inputs/X_freq_test_CNNKAN_V2.npy",
        "labels":  "data_samples/labels/y_test_CNNKAN_V2.npy",
    },
}


def resolve(path_str):
    """Resolve caminho relativo à raiz do repositório."""
    p = ROOT / path_str
    if not p.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {p}")
    return str(p)


def prepare_input(arr, onnx_shape):
    """Retorna primeira amostra com shape compatível com o ONNX (adiciona dim de canal se necessário)."""
    sample = arr[0:1].astype(np.float32)
    # X_test_sample.npy é (N, 2052) mas o modelo espera (N, 2052, 1)
    if len(onnx_shape) == 3 and sample.ndim == 2:
        sample = sample[:, :, np.newaxis]
    return sample


def build_session(model_path, provider):
    """
    Cria sessão ONNX Runtime otimizada para a Jetson Orin Nano Super.

    Hierarquia de providers:
      auto → TensorRT (FP16, Tensor Cores) → CUDA → CPU
      trt  → TensorRT → CPU
      cuda → CUDA → CPU
      cpu  → CPU
    """
    sess_opts = ort.SessionOptions()
    # Aplica todas as otimizações de grafo disponíveis (fusão de ops, eliminação de nós mortos, etc.)
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Sequencial é mais eficiente para batch=1 (sem overhead de paralelismo de ops)
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # Orin Nano Super: 6 núcleos Cortex-A78AE
    sess_opts.intra_op_num_threads = 6
    sess_opts.enable_mem_pattern = True
    sess_opts.enable_cpu_mem_arena = True

    # Cria pasta de cache TRT se não existir
    trt_cache_dir = str(ROOT / "trt_cache")
    os.makedirs(trt_cache_dir, exist_ok=True)

    trt_opts = {
        "device_id": 0,
        "trt_max_workspace_size": 1 << 30,  # 1 GB de workspace para TRT
        "trt_fp16_enable": True,            # FP16 nos Tensor Cores Ampere da Orin
        "trt_engine_cache_enable": True,    # Evita recompilar o engine em execuções futuras
        "trt_engine_cache_path": trt_cache_dir,
    }
    cuda_opts = {
        "device_id": 0,
        "arena_extend_strategy": "kNextPowerOfTwo",
        "cudnn_conv_algo_search": "EXHAUSTIVE",  # Encontra o melhor algo para cada conv
        "do_copy_in_default_stream": True,
    }

    provider_lists = {
        "auto": [("TensorrtExecutionProvider", trt_opts),
                 ("CUDAExecutionProvider",     cuda_opts),
                 "CPUExecutionProvider"],
        "trt":  [("TensorrtExecutionProvider", trt_opts),
                 "CPUExecutionProvider"],
        "cuda": [("CUDAExecutionProvider", cuda_opts),
                 "CPUExecutionProvider"],
        "cpu":  ["CPUExecutionProvider"],
    }

    session = ort.InferenceSession(
        model_path,
        sess_options=sess_opts,
        providers=provider_lists[provider],
    )
    active = session.get_providers()[0]
    return session, active


def compute_accuracy(session, config, input_details):
    """Avalia acurácia Top-1 no conjunto de teste completo (1000 amostras)."""
    if config["labels"] is None:
        return None

    data_1 = np.load(resolve(config["input_1"])).astype(np.float32)
    if data_1.ndim == 2:
        data_1 = data_1[:, :, np.newaxis]

    labels = np.load(resolve(config["labels"])).astype(int)
    has_input_2 = config["input_2"] is not None and len(input_details) > 1

    if has_input_2:
        data_2 = np.load(resolve(config["input_2"])).astype(np.float32)

    correct = 0
    for i in range(len(labels)):
        inputs = {input_details[0].name: data_1[i:i+1]}
        if has_input_2:
            inputs[input_details[1].name] = data_2[i:i+1]
        preds = session.run(None, inputs)
        if np.argmax(preds[0], axis=1)[0] == labels[i]:
            correct += 1

    return correct / len(labels) * 100.0


def run_benchmark(task_name, num_runs=100, warmup=20, provider="auto", full_accuracy=False):
    """Executa benchmark de latência e opcionalmente avalia acurácia."""
    print(f"\n{'='*55}")
    print(f"  TASK: {task_name.upper()}")
    print(f"{'='*55}")

    config = CONFIG_MAP[task_name]
    model_path = resolve(config["model"])

    session, active_provider = build_session(model_path, provider)
    print(f"Provider ativo:  {active_provider}")

    if "Tensorrt" not in active_provider and "CUDA" not in active_provider:
        print("AVISO: rodando na CPU. Verifique a instalação do JetPack 6 na Orin!")

    input_details = session.get_inputs()

    # Prepara inputs de benchmark (batch = 1, simula inferência em tempo real)
    data_1 = np.load(resolve(config["input_1"])).astype(np.float32)
    input_data_1 = prepare_input(data_1, input_details[0].shape)
    onnx_inputs = {input_details[0].name: input_data_1}

    has_input_2 = config["input_2"] is not None and len(input_details) > 1
    if has_input_2:
        data_2 = np.load(resolve(config["input_2"])).astype(np.float32)
        input_data_2 = prepare_input(data_2, input_details[1].shape)
        onnx_inputs[input_details[1].name] = input_data_2
        print(f"Inputs:          Tempo {input_data_1.shape} | Frequência {input_data_2.shape}")
    else:
        print(f"Input:           {input_data_1.shape}")

    # Warm-up — estabiliza GPU clock e preenche caches cuDNN/TRT
    print(f"Warm-up ({warmup} runs)...", end=" ", flush=True)
    for _ in range(warmup):
        session.run(None, onnx_inputs)
    print("OK")

    # Benchmark — mede cada run individualmente para estatísticas de distribuição
    print(f"Benchmark ({num_runs} runs)...", end=" ", flush=True)
    latencies_ms = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        preds = session.run(None, onnx_inputs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    print("OK")

    lat = np.array(latencies_ms)
    mean_ms = lat.mean()
    std_ms  = lat.std()
    p50_ms  = np.percentile(lat, 50)
    p95_ms  = np.percentile(lat, 95)
    p99_ms  = np.percentile(lat, 99)
    fps     = 1000.0 / mean_ms

    # Acurácia Top-1 no conjunto completo (opcional)
    accuracy = None
    if full_accuracy:
        print("Acurácia (1000 amostras)...", end=" ", flush=True)
        accuracy = compute_accuracy(session, config, input_details)
        status = f"{accuracy:.2f}%" if accuracy is not None else "N/A (sem labels)"
        print(status)

    # Relatório individual
    print(f"\n{'='*55}")
    print(f"  RESULTADOS — {os.path.basename(model_path)}")
    print(f"{'='*55}")
    print(f"  Provider:       {active_provider}")
    print(f"  Latência Média: {mean_ms:>8.3f} ms")
    print(f"  Desvio Padrão:  {std_ms:>8.3f} ms")
    print(f"  P50:            {p50_ms:>8.3f} ms")
    print(f"  P95:            {p95_ms:>8.3f} ms")
    print(f"  P99:            {p99_ms:>8.3f} ms")
    print(f"  Throughput:     {fps:>8.2f} FPS")
    if accuracy is not None:
        print(f"  Acurácia Top-1: {accuracy:>7.2f} %")
    else:
        print(f"  Acurácia Top-1:      N/A")
    print(f"{'='*55}\n")

    return {
        "task":             task_name,
        "model":            os.path.basename(model_path),
        "provider":         active_provider,
        "latency_mean_ms":  round(mean_ms, 3),
        "latency_std_ms":   round(std_ms, 3),
        "p50_ms":           round(p50_ms, 3),
        "p95_ms":           round(p95_ms, 3),
        "p99_ms":           round(p99_ms, 3),
        "fps":              round(fps, 2),
        "accuracy_top1":    round(accuracy, 2) if accuracy is not None else None,
    }


def save_csv(results, path):
    """Salva resultados em CSV para uso nas tabelas do paper."""
    if not results:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Resultados salvos em: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark ONNX — Jetson Orin Nano Super | MAFAULDA (18 classes)"
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=list(CONFIG_MAP.keys()) + ["all"],
        default="all",
        help="Modelo a testar. Use 'all' para rodar todos em sequência (padrão: all)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=100,
        help="Inferências para calcular latência e estatísticas (padrão: 100)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Inferências de aquecimento antes da medição (padrão: 20)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="auto",
        choices=["auto", "trt", "cuda", "cpu"],
        help=(
            "Execution provider: "
            "auto=TRT->CUDA->CPU | trt=TensorRT | cuda=CUDA | cpu=CPU "
            "(padrão: auto)"
        ),
    )
    parser.add_argument(
        "--accuracy",
        action="store_true",
        help="Avaliar acurácia Top-1 no conjunto de teste completo (1000 amostras)",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        metavar="ARQUIVO",
        help="Salvar resultados em CSV para as tabelas do paper (ex: --csv resultados.csv)",
    )

    args = parser.parse_args()
    tasks = list(CONFIG_MAP.keys()) if args.task == "all" else [args.task]

    all_results = []
    for task in tasks:
        try:
            result = run_benchmark(
                task,
                num_runs=args.runs,
                warmup=args.warmup,
                provider=args.provider,
                full_accuracy=args.accuracy,
            )
            all_results.append(result)
        except Exception as e:
            print(f"ERRO em [{task}]: {e}", file=sys.stderr)

    # Tabela comparativa resumida (só quando roda mais de 1 modelo)
    if len(all_results) > 1:
        W = 85
        print("\n" + "=" * W)
        print("  RESUMO COMPARATIVO — Jetson Orin Nano Super | MAFAULDA 18 classes")
        print("=" * W)
        print(f"  {'Task':<28} {'Provider':<14} {'Mean ms':>8} {'P95 ms':>8} {'FPS':>8} {'Acc%':>8}")
        print("-" * W)
        for r in all_results:
            acc_str = f"{r['accuracy_top1']:>7.2f}%" if r["accuracy_top1"] is not None else "     N/A"
            prov = r["provider"].replace("ExecutionProvider", "")
            print(
                f"  {r['task']:<28} {prov:<14} "
                f"{r['latency_mean_ms']:>8.3f} {r['p95_ms']:>8.3f} "
                f"{r['fps']:>8.2f} {acc_str:>8}"
            )
        print("=" * W + "\n")

    if args.csv:
        save_csv(all_results, args.csv)
