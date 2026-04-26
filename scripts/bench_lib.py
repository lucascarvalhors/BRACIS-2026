"""Biblioteca compartilhada para o pipeline de benchmark BRACIS-2026.

Centraliza:
- CONFIG_MAP: 6 modelos com paths de ONNX, inputs (time/freq), labels
- prepare_input(): normaliza shapes (adiciona canal se necessario)
- load_arrays(): carrega .npy com tratamento
- ProjectPaths: helpers de path consistentes
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# ROOT do projeto (auto-detectado: 2 niveis acima deste arquivo OU env BRACIS_ROOT)
ROOT = Path(os.environ.get("BRACIS_ROOT", str(Path(__file__).resolve().parent.parent)))


@dataclass
class ModelConfig:
    task: str
    onnx_path: str           # relativo a ROOT
    input_paths: list[str]   # relativos a ROOT (1 ou 2 inputs)
    input_names: list[str]   # nomes dos inputs do grafo ONNX
    label_path: Optional[str] = None
    n_classes: int = 18
    family: str = ""         # baseline / edge / kan / mobilenet — pra agrupar plots

    def abs_onnx(self) -> Path:
        return ROOT / self.onnx_path

    def abs_inputs(self) -> list[Path]:
        return [ROOT / p for p in self.input_paths]

    def abs_label(self) -> Optional[Path]:
        return ROOT / self.label_path if self.label_path else None


CONFIG_MAP: dict[str, ModelConfig] = {
    "cnn_original": ModelConfig(
        task="cnn_original",
        onnx_path="models/cnn_original/modelo_CNN_original_v3.onnx",
        input_paths=["data_samples/inputs/X_test_sample.npy"],
        input_names=["input"],
        label_path=None,  # nao ha y_test correspondente
        family="baseline",
    ),
    "cnn_optimized": ModelConfig(
        task="cnn_optimized",
        onnx_path="models/cnn_optimized/model_edge_CNN_otimizada_V5.onnx",
        input_paths=[
            "data_samples/inputs/X_time_test_sample_CNN_Otimizada.npy",
            "data_samples/inputs/X_freq_test_sample_CNN_Otimizada.npy",
        ],
        input_names=["input_time", "input_freq"],
        label_path="data_samples/labels/y_test_sample_CNN_Otimizada.npy",
        family="edge",
    ),
    "cnn_kan_interpretability": ModelConfig(
        task="cnn_kan_interpretability",
        onnx_path="models/cnn_kan_interpretability/model_CNN_KAN_MAFAULDA_V1.onnx",
        input_paths=[
            "data_samples/inputs/X_time_test_CNNKAN_V1.npy",
            "data_samples/inputs/X_freq_test_CNNKAN_V1.npy",
        ],
        input_names=["input_time", "input_freq"],
        label_path="data_samples/labels/y_test_CNNKAN_V1.npy",
        family="kan",
    ),
    "cnn_kan_kd": ModelConfig(
        task="cnn_kan_kd",
        onnx_path="models/cnn_kan_kd/model_CNN_KAN_Student_KD_MAFAULDA_V3.onnx",
        input_paths=[
            "data_samples/inputs/X_time_test_CNNKAN_KD_V3.npy",
            "data_samples/inputs/X_freq_test_CNNKAN_KD_V3.npy",
        ],
        input_names=["input_time_student", "input_freq_student"],
        label_path="data_samples/labels/y_test_CNNKAN_KD_V3.npy",
        family="kan",
    ),
    "mobilenet_v3_standard": ModelConfig(
        task="mobilenet_v3_standard",
        onnx_path="models/mobilenet_v3_standard/model_MobileNetV3_1D_Jetson.onnx",
        input_paths=[
            "data_samples/inputs/X_time_test_sample_MNV3_1D.npy",
            "data_samples/inputs/X_freq_test_sample_MNV3_1D.npy",
        ],
        input_names=["input_time", "input_freq"],
        label_path="data_samples/labels/y_test_sample_MNV3_1D.npy",
        family="mobilenet",
    ),
    "mobilenet_v3_kan": ModelConfig(
        task="mobilenet_v3_kan",
        onnx_path="models/mobilenet_v3_kan/model_CNN_KAN_MAFAULDA_V2.onnx",
        input_paths=[
            "data_samples/inputs/X_time_test_CNNKAN_V2.npy",
            "data_samples/inputs/X_freq_test_CNNKAN_V2.npy",
        ],
        input_names=["input_time", "input_freq"],
        label_path="data_samples/labels/y_test_CNNKAN_V2.npy",
        family="mobilenet",
    ),
}


def prepare_input(arr: np.ndarray, expected_rank: int = 3) -> np.ndarray:
    """Garante shape (B, *, 1) se rank esperado for 3 e arr tem rank 2."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == expected_rank - 1:
        arr = arr[..., None]  # adiciona dim de canal
    return arr


def load_inputs(cfg: ModelConfig, n: Optional[int] = None) -> list[np.ndarray]:
    """Carrega todos os inputs de um modelo. n: limita a primeiras N amostras."""
    arrs = []
    for p in cfg.abs_inputs():
        a = np.load(p).astype(np.float32, copy=False)
        a = prepare_input(a)
        if n is not None:
            a = a[:n]
        arrs.append(a)
    return arrs


def load_labels(cfg: ModelConfig) -> Optional[np.ndarray]:
    if not cfg.label_path:
        return None
    return np.load(cfg.abs_label()).astype(np.int64, copy=False)


def make_feed(cfg: ModelConfig, batch_arrays: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Constroi dict {input_name: tensor} para ORT."""
    return {name: arr for name, arr in zip(cfg.input_names, batch_arrays)}


# Lista canonical de configs (precision/provider) que rodaremos
@dataclass
class RunConfig:
    name: str               # ex: "fp32_cpu", "int8_trt", "trt_engine_fp16"
    backend: str            # "ort" | "trt_engine"
    precision: str          # "fp32" | "fp16" | "int8"
    provider: str = ""      # apenas se backend=ort: cpu | cuda | trt
    description: str = ""


RUN_CONFIGS: list[RunConfig] = [
    RunConfig("fp32_cpu",         "ort",        "fp32", "cpu",
              "ONNX FP32 + CPUExecutionProvider"),
    RunConfig("fp32_cuda",        "ort",        "fp32", "cuda",
              "ONNX FP32 + CUDAExecutionProvider"),
    RunConfig("fp16_cuda",        "ort",        "fp16", "cuda",
              "ONNX FP16 (convertido) + CUDAExecutionProvider"),
    RunConfig("fp16_trt",         "ort",        "fp16", "trt",
              "ONNX FP32 + TensorrtExecutionProvider em FP16"),
    RunConfig("int8_trt",         "ort",        "int8", "trt",
              "ONNX INT8 (PTQ) + TensorrtExecutionProvider"),
    RunConfig("trt_engine_fp16",  "trt_engine", "fp16",
              description="trtexec engine FP16 (standalone)"),
    RunConfig("trt_engine_int8",  "trt_engine", "int8",
              description="trtexec engine INT8 (com cache calib)"),
]


# Nome dos labels MAFAULDA (18 classes)
# Ajustar se o paper requer outros nomes
MAFAULDA_CLASSES = [
    "normal",
    "horizontal_misalignment_0.5mm", "horizontal_misalignment_1.0mm",
    "horizontal_misalignment_1.5mm", "horizontal_misalignment_2.0mm",
    "vertical_misalignment_0.51mm", "vertical_misalignment_0.63mm",
    "vertical_misalignment_1.27mm", "vertical_misalignment_1.40mm",
    "vertical_misalignment_1.78mm", "vertical_misalignment_1.90mm",
    "imbalance_6g", "imbalance_10g", "imbalance_15g", "imbalance_20g",
    "imbalance_25g", "imbalance_30g", "imbalance_35g",
]
