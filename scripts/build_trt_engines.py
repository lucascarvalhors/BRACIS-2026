#!/usr/bin/env python3
"""Compila engines TensorRT (.engine) standalone para os 6 modelos via trtexec.

Variantes:
- FP16: usa ONNX FP32 + flag --fp16
- INT8: usa ONNX INT8 (QDQ) gerado por quantize_models.py + flag --int8

Saida: ao lado do ONNX, com sufixos _fp16.engine e _int8.engine

Requisitos:
- /usr/src/tensorrt/bin/trtexec disponivel
- onnx_int8.onnx ja gerado (rodar quantize_models.py antes)

Uso (na Jetson):
    python3 scripts/build_trt_engines.py
    python3 scripts/build_trt_engines.py --task cnn_optimized
    python3 scripts/build_trt_engines.py --skip-int8
"""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import onnx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_lib import CONFIG_MAP, ModelConfig

TRTEXEC = os.environ.get("TRTEXEC", "/usr/src/tensorrt/bin/trtexec")
WORKSPACE_MB = 2048  # 2 GB workspace na Jetson Orin Nano (8GB total)


def get_input_shapes(cfg: ModelConfig, batch: int = 1) -> dict[str, tuple[int, ...]]:
    """Le shapes dos inputs do ONNX, fixa batch."""
    m = onnx.load(str(cfg.abs_onnx()))
    shapes: dict[str, tuple[int, ...]] = {}
    for inp in m.graph.input:
        dims = []
        for d in inp.type.tensor_type.shape.dim:
            v = d.dim_value
            dims.append(v if v > 0 else batch)
        # Forca batch dim no slot 0 = 'batch'
        if len(dims) > 0:
            dims[0] = batch
        shapes[inp.name] = tuple(dims)
    return shapes


def is_dynamic(onnx_path: Path) -> bool:
    """Retorna True se algum input tem dim simbolica/dinamica."""
    m = onnx.load(str(onnx_path))
    for inp in m.graph.input:
        for d in inp.type.tensor_type.shape.dim:
            if d.dim_value <= 0:  # 0 ou dim_param
                return True
    return False


def shapes_arg(shapes: dict[str, tuple[int, ...]]) -> str:
    """Formato trtexec: name:DxDxD,name:DxDxD"""
    return ",".join(f"{n}:{'x'.join(str(d) for d in s)}" for n, s in shapes.items())


def engine_path(cfg: ModelConfig, precision: str) -> Path:
    p = cfg.abs_onnx()
    return p.with_name(p.stem + f"_{precision}.engine")


def int8_onnx_path(cfg: ModelConfig) -> Path:
    p = cfg.abs_onnx()
    return p.with_name(p.stem + "_int8.onnx")


def run_trtexec(cmd: list[str], log_path: Path) -> tuple[int, float]:
    """Executa trtexec, salva log, retorna (rc, build_time_seconds)."""
    print(f"  $ {' '.join(cmd)}")
    t0 = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    return proc.returncode, dt


def build_engine(cfg: ModelConfig, precision: str, force: bool = False) -> dict:
    """precision: 'fp16' ou 'int8'."""
    shapes = get_input_shapes(cfg, batch=1)
    sh = shapes_arg(shapes)
    out = engine_path(cfg, precision)
    log = out.with_suffix(".log")

    if precision == "fp16":
        src = cfg.abs_onnx()
        flags = ["--fp16"]
    elif precision == "int8":
        src = int8_onnx_path(cfg)
        if not src.exists():
            return {"task": cfg.task, "precision": precision, "ok": False,
                    "error": f"ONNX INT8 nao existe: {src.name} (rode quantize_models.py)",
                    "size_mb": None, "build_time_s": None}
        # --int8 + --fp16 permite fallback FP16 para layers nao quantizados
        flags = ["--int8", "--fp16"]
    else:
        raise ValueError(precision)

    if out.exists() and not force:
        sz = out.stat().st_size / 1e6
        print(f"  [{precision}] engine ja existe: {out.name} ({sz:.2f} MB) - skip")
        return {"task": cfg.task, "precision": precision, "ok": True,
                "size_mb": sz, "build_time_s": None, "skipped": True}

    cmd = [
        TRTEXEC,
        f"--onnx={src}",
        f"--saveEngine={out}",
        f"--memPoolSize=workspace:{WORKSPACE_MB}",
        "--useCudaGraph",
        "--separateProfileRun",
        "--verbose",
        *flags,
    ]
    # Shapes args apenas se modelo for dinamico (TRT rejeita em modelos estaticos)
    if is_dynamic(src):
        cmd.insert(4, f"--minShapes={sh}")
        cmd.insert(5, f"--optShapes={sh}")
        cmd.insert(6, f"--maxShapes={sh}")
    print(f"\n[ {cfg.task} / {precision} ]")
    print(f"  shapes: {sh}")
    rc, dt = run_trtexec(cmd, log)
    if rc != 0:
        print(f"  [ERRO] rc={rc} - veja log: {log}")
        # mostra ultimas linhas do log
        try:
            tail = log.read_text(errors="replace").splitlines()[-15:]
            print("  --- tail do log ---")
            for ln in tail:
                print(f"  | {ln}")
        except Exception:
            pass
        return {"task": cfg.task, "precision": precision, "ok": False,
                "error": f"trtexec rc={rc}", "size_mb": None, "build_time_s": dt}

    sz = out.stat().st_size / 1e6
    print(f"  [OK] {out.name} {sz:.2f} MB - build {dt:.1f}s")
    return {"task": cfg.task, "precision": precision, "ok": True,
            "size_mb": sz, "build_time_s": dt}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all")
    ap.add_argument("--skip-fp16", action="store_true")
    ap.add_argument("--skip-int8", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    tasks = list(CONFIG_MAP.keys()) if args.task == "all" else [args.task]
    if args.task != "all" and args.task not in CONFIG_MAP:
        print(f"[!] task desconhecida: {args.task}", file=sys.stderr)
        return 2

    if not Path(TRTEXEC).exists():
        print(f"[!] trtexec nao encontrado em {TRTEXEC}", file=sys.stderr)
        return 3

    print(f"trtexec: {TRTEXEC}")
    print(f"workspace: {WORKSPACE_MB} MB")
    print(f"tasks: {tasks}\n")

    t0 = time.time()
    results: list[dict] = []
    for t in tasks:
        cfg = CONFIG_MAP[t]
        if not args.skip_fp16:
            results.append(build_engine(cfg, "fp16", force=args.force))
        if not args.skip_int8:
            results.append(build_engine(cfg, "int8", force=args.force))

    print(f"\n{'='*80}\nResumo (tempo total: {time.time()-t0:.1f}s)")
    print(f"{'task':30s} {'precision':10s} {'size (MB)':>10s} {'build (s)':>10s} {'status':>8s}")
    for r in results:
        st = "OK" if r["ok"] else "FAIL"
        if r.get("skipped"):
            st = "SKIP"
        sz = f"{r['size_mb']:.2f}" if r["size_mb"] else "---"
        bt = f"{r['build_time_s']:.1f}" if r["build_time_s"] else "---"
        print(f"{r['task']:30s} {r['precision']:10s} {sz:>10s} {bt:>10s} {st:>8s}")

    fails = [r for r in results if not r["ok"]]
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
