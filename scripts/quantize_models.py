#!/usr/bin/env python3
"""Gera versoes FP16 e INT8 (PTQ) dos 6 modelos ONNX BRACIS-2026.

FP16:  conversao de pesos via onnxconverter_common.float16 (preserva grafo)
INT8:  PTQ estatico via onnxruntime.quantization.quantize_static
       calibracao com primeiras N_CALIB amostras (default 200) por modelo

Saida: ao lado do ONNX original, com sufixos _fp16.onnx e _int8.onnx

Uso (na Jetson):
    python3 scripts/quantize_models.py
    python3 scripts/quantize_models.py --task cnn_optimized --skip-int8
    python3 scripts/quantize_models.py --n-calib 100
"""
from __future__ import annotations
import argparse
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Iterator

import numpy as np
import onnx

# Path local para importar bench_lib
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_lib import CONFIG_MAP, ModelConfig, load_inputs

# Silencia warnings barulhentos da quantizacao
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def fp16_path(cfg: ModelConfig) -> Path:
    p = cfg.abs_onnx()
    return p.with_name(p.stem + "_fp16.onnx")


def int8_path(cfg: ModelConfig) -> Path:
    p = cfg.abs_onnx()
    return p.with_name(p.stem + "_int8.onnx")


def preproc_path(cfg: ModelConfig) -> Path:
    p = cfg.abs_onnx()
    return p.with_name(p.stem + "_preproc.onnx")


def convert_fp16(cfg: ModelConfig, force: bool = False) -> bool:
    """Converte pesos FP32 -> FP16 mantendo o grafo. Retorna True se gerou."""
    out = fp16_path(cfg)
    if out.exists() and not force:
        print(f"  [fp16] ja existe: {out.name} ({out.stat().st_size/1e6:.2f} MB)")
        return False
    from onnxconverter_common.float16 import convert_float_to_float16

    src = onnx.load(str(cfg.abs_onnx()))
    # keep_io_types=True: mantem inputs/outputs em FP32 (mais robusto p/ pipeline)
    dst = convert_float_to_float16(
        src,
        keep_io_types=True,
        disable_shape_infer=False,
    )
    onnx.save(dst, str(out))
    print(f"  [fp16] gerado: {out.name} ({out.stat().st_size/1e6:.2f} MB)")
    return True


class CalibReader:
    """Calibration data reader para ORT static quantization.

    Le N amostras dos arrays carregados e fornece em formato
    {input_name: tensor[1, ...]} um por vez.
    """
    def __init__(self, cfg: ModelConfig, n: int):
        self.cfg = cfg
        arrays = load_inputs(cfg, n=n)  # cada arr: (n, ...)
        self.n = arrays[0].shape[0]
        # Normaliza para batch=1: (n, ...) -> n samples cada (1, ...)
        self.batches: list[dict[str, np.ndarray]] = []
        for i in range(self.n):
            feed = {}
            for name, arr in zip(cfg.input_names, arrays):
                feed[name] = arr[i:i+1].astype(np.float32, copy=False)
            self.batches.append(feed)
        self._iter: Iterator[dict[str, np.ndarray]] = iter(self.batches)

    def get_next(self):
        try:
            return next(self._iter)
        except StopIteration:
            return None

    def rewind(self):
        self._iter = iter(self.batches)


def _fix_batch_dim(model: "onnx.ModelProto", batch: int = 1) -> "onnx.ModelProto":
    """Substitui dim simbolica do batch (dim 0 dos inputs) por valor fixo."""
    for inp in model.graph.input:
        dim = inp.type.tensor_type.shape.dim
        if len(dim) == 0:
            continue
        d0 = dim[0]
        if d0.dim_value <= 0:
            d0.Clear()
            d0.dim_value = batch
    # outputs tambem
    for out in model.graph.output:
        dim = out.type.tensor_type.shape.dim
        if len(dim) == 0:
            continue
        d0 = dim[0]
        if d0.dim_value <= 0:
            d0.Clear()
            d0.dim_value = batch
    # Limpa value_info com dims simbolicas (forca re-infer no shape inference)
    while len(model.graph.value_info) > 0:
        model.graph.value_info.pop()
    return model


def _find_se_nodes(model: "onnx.ModelProto") -> list[str]:
    """Lista nodes a EXCLUIR da quantizacao (Squeeze-Excite blocks).

    Inclui Gemm/MatMul/Conv que pertencem a se_fc1/se_fc2 e seus BiasAdd/ReadVariableOp.
    Esses nodes geram QDQ que TRT 10.3 nao consegue processar.
    """
    skip = []
    for n in model.graph.node:
        name = n.name.lower()
        # padroes observados: '..._se_fc1', '..._se_fc2', '...se_fc1/biasadd'
        if "_se_fc" in name or "/se_fc" in name:
            skip.append(n.name)
        elif "se_fc1" in name or "se_fc2" in name:
            skip.append(n.name)
    return skip


def quantize_int8(cfg: ModelConfig, n_calib: int, force: bool = False,
                   exclude_se: bool = True, conv_only: bool = True) -> bool:
    """Quantizacao INT8 estatica com calibracao."""
    out = int8_path(cfg)
    if out.exists() and not force:
        print(f"  [int8] ja existe: {out.name} ({out.stat().st_size/1e6:.2f} MB)")
        return False

    from onnxruntime.quantization import (
        quantize_static, QuantType, QuantFormat, CalibrationMethod,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    src = cfg.abs_onnx()
    pre = preproc_path(cfg)

    # 1) Fixa batch=1 no modelo (evita 'Incomplete symbolic shape inference')
    print(f"  [int8] fixando batch=1...")
    fixed_path = pre.with_name(pre.stem + "_fixedbatch.onnx")
    src_model = onnx.load(str(src))
    src_model = _fix_batch_dim(src_model, batch=1)
    onnx.save(src_model, str(fixed_path))

    # 2) Pre-processamento (skip_symbolic_shape=True por seguranca)
    print(f"  [int8] pre-process...")
    quant_pre_process(
        input_model=str(fixed_path),
        output_model_path=str(pre),
        skip_optimization=False,
        skip_onnx_shape=False,
        skip_symbolic_shape=True,
    )

    # Identifica nodes SE a excluir (TRT 10.3 nao processa QDQ neles)
    nodes_to_exclude: list[str] = []
    if exclude_se:
        pre_model = onnx.load(str(pre))
        nodes_to_exclude = _find_se_nodes(pre_model)
        if nodes_to_exclude:
            print(f"  [int8] excluindo {len(nodes_to_exclude)} nodes SE: "
                  f"{nodes_to_exclude[:3]}{'...' if len(nodes_to_exclude)>3 else ''}")

    # conv_only: quantiza apenas Conv (89-100% dos MACs nos modelos),
    # evita problemas de TF->ONNX QDQ em Gemm/MatMul/BiasAdd com TRT 10.3
    op_types = ["Conv", "ConvTranspose"] if conv_only else None

    print(f"  [int8] calibrando com {n_calib} amostras "
          f"(op_types={op_types or 'default'}, exclude_se={exclude_se})...")
    reader = CalibReader(cfg, n=n_calib)
    quantize_static(
        model_input=str(pre),
        model_output=str(out),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,         # QDQ = compativel com TensorRT INT8
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=op_types,
        nodes_to_exclude=nodes_to_exclude,
        extra_options={
            "ActivationSymmetric": True,      # TRT prefere simetrico
            "WeightSymmetric": True,
        },
    )
    print(f"  [int8] gerado: {out.name} ({out.stat().st_size/1e6:.2f} MB)")
    # remove arquivos intermediarios
    for tmp in (pre, fixed_path):
        try:
            tmp.unlink()
        except Exception:
            pass
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all", help="all ou nome de 1 modelo")
    ap.add_argument("--skip-fp16", action="store_true")
    ap.add_argument("--skip-int8", action="store_true")
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-exclude-se", action="store_true",
                    help="NAO excluir SE blocks da quantizacao (default: excluir)")
    ap.add_argument("--no-conv-only", action="store_true",
                    help="quantizar tudo (default: SO Conv/ConvTranspose para evitar QDQ ruim)")
    args = ap.parse_args()

    tasks = list(CONFIG_MAP.keys()) if args.task == "all" else [args.task]
    if args.task != "all" and args.task not in CONFIG_MAP:
        print(f"[!] task desconhecida: {args.task}\nDisponiveis: {list(CONFIG_MAP)}", file=sys.stderr)
        return 2

    print(f"Tasks: {tasks}")
    print(f"FP16: {'skip' if args.skip_fp16 else 'gerar'}")
    print(f"INT8: {'skip' if args.skip_int8 else f'gerar (calib={args.n_calib})'}")
    print(f"Force: {args.force}\n")

    t0 = time.time()
    summary: list[dict] = []
    for t in tasks:
        cfg = CONFIG_MAP[t]
        print(f"\n[ {t} ]  ONNX: {cfg.onnx_path}")
        sz_fp32 = cfg.abs_onnx().stat().st_size

        sz_fp16 = None
        if not args.skip_fp16:
            try:
                convert_fp16(cfg, force=args.force)
                sz_fp16 = fp16_path(cfg).stat().st_size
            except Exception as e:
                print(f"  [fp16] ERRO: {e}")

        sz_int8 = None
        if not args.skip_int8:
            try:
                quantize_int8(cfg, n_calib=args.n_calib, force=args.force,
                              exclude_se=not args.no_exclude_se,
                              conv_only=not args.no_conv_only)
                sz_int8 = int8_path(cfg).stat().st_size
            except Exception as e:
                import traceback
                print(f"  [int8] ERRO: {e}")
                traceback.print_exc()

        summary.append({
            "task": t,
            "fp32_mb": sz_fp32 / 1e6,
            "fp16_mb": sz_fp16 / 1e6 if sz_fp16 else None,
            "int8_mb": sz_int8 / 1e6 if sz_int8 else None,
        })

    print(f"\n{'='*70}\nResumo (tempo total: {time.time()-t0:.1f}s)")
    print(f"{'task':30s} {'FP32 (MB)':>10s} {'FP16 (MB)':>10s} {'INT8 (MB)':>10s} {'INT8/FP32':>10s}")
    for s in summary:
        ratio = (s["int8_mb"] / s["fp32_mb"]) if s["int8_mb"] else None
        print(f"{s['task']:30s} {s['fp32_mb']:10.2f} "
              f"{(s['fp16_mb'] or 0):10.2f} {(s['int8_mb'] or 0):10.2f} "
              f"{(f'{ratio:.2f}' if ratio else '---'):>10s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
