import onnxruntime as ort
import numpy as np
import time
import argparse
import os

# ==========================================
# 1. MAPEAMENTO DE MODELOS E DADOS
# ==========================================
# Esse dicionário garante que o modelo certo sempre carregue o dado certo.
CONFIG_MAP = {
    "cnn_original": {
        "model": "models/cnn_original/modelo_CNN_original_v3.onnx",
        "input_1": "data_samples/inputs/X_test_sample.npy",
        "input_2": None # Usa apenas 1 input
    },
    "cnn_optimized": {
        "model": "models/cnn_optimized/model_edge_CNN_otimizada_V5.onnx",
        "input_1": "data_samples/inputs/X_time_test_sample_CNN_Otimizada.npy",
        "input_2": None
    },
    "cnn_kan_kd": {
        "model": "models/cnn_kan_kd/model_CNN_KAN_Student_KD_MAFAULDA_V3.onnx",
        "input_1": "data_samples/inputs/X_time_test_CNNKAN_KD_V3.npy",
        "input_2": "data_samples/inputs/X_freq_test_CNNKAN_KD_V3.npy" # Usa 2 inputs (Híbrido)
    },
    "cnn_kan_interpretbility": {
    "model": "models/cnn_kan_interpretability/model_CNN_KAN_MAFAULDA_V1.onnx",
    "input_1": "data_samples/inputs/X_time_test_CNNKAN_V1.npy",
    "input_2": "data_samples/inputs/X_freq_test_CNNKAN_V1.npy"  # Híbrido
    },
    "mobilenet_v3_standard": {
        "model": "models/mobilenet_v3_standard/model_MobileNetV3_1D_Jetson.onnx",
        "input_1": "data_samples/inputs/X_time_test_sample_MNV3_1D.npy",
        "input_2": None
    },
    "mobilenet_v3_kan": {
        "model": "models/mobilenet_v3_kan/model_CNN_KAN_MAFAULDA_V2.onnx",
        "input_1": "data_samples/inputs/X_time_test_CNNKAN_V2.npy",
        "input_2": "data_samples/inputs/X_freq_test_CNNKAN_V2.npy" # Usa 2 inputs (Híbrido)
    }
}

def check_file_exists(filepath):
    # Ajuste: se rodar de dentro da pasta 'scripts', ele volta um nível (..) para achar as pastas
    if not os.path.exists(filepath):
        fallback_path = os.path.join("..", filepath)
        if os.path.exists(fallback_path):
            return fallback_path
        raise FileNotFoundError(f"❌ Arquivo não encontrado: {filepath}. Verifique a árvore de diretórios.")
    return filepath

def run_inference(task_name, num_runs=50):
    print(f"\nIniciando inferência para a task: [{task_name.upper()}]")
    
    config = CONFIG_MAP[task_name]
    model_path = check_file_exists(config["model"])

    # ==========================================
    # 2. INICIALIZAÇÃO DO ONNX RUNTIME (JETSON)
    # ==========================================
    # Tenta usar a GPU (CUDA), se falhar, cai para CPU
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(model_path, providers=providers)
    
    active_providers = session.get_providers()
    print(f"ONNX Runtime carregado usando: {active_providers[0]}")
    if 'CUDAExecutionProvider' not in active_providers:
        print("AVISO: CUDA não detectado. Rodando na CPU. Verifique a instalação do JetPack!")

    # Descobre o nome da camada de entrada que o ONNX espera
    input_details = session.get_inputs()
    
    # ==========================================
    # 3. CARREGAMENTO DOS DADOS (.npy)
    # ==========================================
    input_1_path = check_file_exists(config["input_1"])
    data_1 = np.load(input_1_path).astype(np.float32)
    # Pegamos apenas a primeira amostra (Batch Size = 1) para simular tempo real
    input_data_1 = data_1[0:1] 
    
    # Prepara o dicionário de inputs para o ONNX
    onnx_inputs = {input_details[0].name: input_data_1}

    # Se o modelo exigir um segundo input (Ex: CNN-KAN KD e MobileNetV3 KAN)
    if config["input_2"] is not None and len(input_details) > 1:
        input_2_path = check_file_exists(config["input_2"])
        data_2 = np.load(input_2_path).astype(np.float32)
        input_data_2 = data_2[0:1]
        onnx_inputs[input_details[1].name] = input_data_2
        print(f"Dados carregados (Híbrido): Tempo {input_data_1.shape} | Frequência {input_data_2.shape}")
    else:
        print(f"Dado carregado: {input_data_1.shape}")

    # ==========================================
    # 4. BENCHMARK (LATÊNCIA E FPS)
    # ==========================================
    print("\n⏳ Realizando Warm-up (Aquecimento da GPU)...")
    for _ in range(10):
        session.run(None, onnx_inputs)

    print(f"⏱️ Medindo latência média em {num_runs} inferências contínuas...")
    start_time = time.perf_counter()
    
    for _ in range(num_runs):
        preds = session.run(None, onnx_inputs)
        
    end_time = time.perf_counter()
    
    total_time = end_time - start_time
    avg_latency_ms = (total_time / num_runs) * 1000
    fps = 1000 / avg_latency_ms

    print("\n" + "="*40)
    print("RESULTADOS DO BENCHMARK")
    print("="*40)
    print(f"Modelo:       {os.path.basename(model_path)}")
    print(f"Latência:     {avg_latency_ms:.2f} ms por amostra")
    print(f"Throughput:   {fps:.2f} FPS")
    print(f"Predição Bruta (Última run): {preds[0][0]}")
    print("="*40 + "\n")

if __name__ == "__main__":
    # Configura os argumentos de terminal
    parser = argparse.ArgumentParser(description="Script de Inferência ONNX para a Jetson Nano (MAFAULDA)")
    parser.add_argument(
        "--task", 
        type=str, 
        required=True, 
        choices=list(CONFIG_MAP.keys()),
        help=f"Escolha o modelo para testar: {list(CONFIG_MAP.keys())}"
    )
    parser.add_argument(
        "--runs", 
        type=int, 
        default=50, 
        help="Número de inferências para calcular a latência média (Padrão: 50)"
    )
    
    args = parser.parse_args()
    
    # Roda o script baseado no argumento passado
    run_inference(args.task, args.runs)