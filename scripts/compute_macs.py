#!/usr/bin/env python3
"""Calcula MACs/FLOPs de cada ONNX manualmente (Conv + MatMul/Gemm + Mul + Add).

Implementacao propria (mais robusta que onnx-tool 1.0.1 que quebrou na nossa Jetson).

Saidas:
- benchmark_results/_summary/model_complexity.csv
- atualiza metrics.json com macs/flops/macs_M/flops_M
"""
from __future__ import annotations
import csv
import json
import sys
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import onnx
from onnx import shape_inference

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_lib import CONFIG_MAP, ROOT  # noqa

warnings.filterwarnings("ignore")
RESULTS_ROOT = ROOT / "benchmark_results"


def _shape_of(value_info, batch=1):
    if value_info is None:
        return None
    try:
        dims = []
        for d in value_info.type.tensor_type.shape.dim:
            v = d.dim_value
            dims.append(v if v > 0 else batch)
        return dims
    except Exception:
        return None


def _set_input_shapes(model, input_shapes: dict[str, list[int]]):
    """Sobrescreve shapes dos inputs do grafo (com batch fixo)."""
    for inp in model.graph.input:
        if inp.name in input_shapes:
            shape = input_shapes[inp.name]
            new_dims = inp.type.tensor_type.shape.dim
            for i, d in enumerate(new_dims):
                d.Clear()
                if i < len(shape):
                    d.dim_value = int(shape[i])


def _prod(seq):
    p = 1
    for v in seq:
        p *= v
    return p


def _conv_macs(node, value_shapes, init_shapes):
    """MACs Conv = sum(out_spatial) * Cout * Cin/groups * sum(kernel_spatial).

    Para Conv1D ONNX (input rank 3 = N,C,L), kernel = (Cout, Cin/groups, K)
    Para Conv2D ONNX (input rank 4 = N,C,H,W), kernel = (Cout, Cin/groups, KH, KW)
    """
    input_name = node.input[0]
    weight_name = node.input[1]
    output_name = node.output[0]

    out_shape = value_shapes.get(output_name)
    w_shape = init_shapes.get(weight_name) or value_shapes.get(weight_name)
    if not out_shape or not w_shape:
        return 0
    # weight shape: [Cout, Cin/groups, *kernel_dims]
    Cout = w_shape[0]
    Cin_per_group = w_shape[1]
    kernel = w_shape[2:]
    out_spatial = out_shape[2:]  # ignora N, Cout
    return _prod(out_spatial) * Cout * Cin_per_group * _prod(kernel)


def _matmul_macs(node, value_shapes, init_shapes):
    """MatMul: A(B, M, K) x B(K, N) -> (B, M, N) => MACs = B*M*N*K"""
    A = node.input[0]; B = node.input[1]
    out = node.output[0]
    A_shape = value_shapes.get(A) or init_shapes.get(A)
    B_shape = init_shapes.get(B) or value_shapes.get(B)
    out_shape = value_shapes.get(out)
    if not B_shape or not out_shape:
        return 0
    K = B_shape[-2] if len(B_shape) >= 2 else 1
    return _prod(out_shape) * K


def _gemm_macs(node, value_shapes, init_shapes):
    """Gemm Y = alpha*A*B + beta*C; MACs = M*N*K"""
    A = node.input[0]; B = node.input[1]
    out = node.output[0]
    A_shape = value_shapes.get(A) or init_shapes.get(A)
    B_shape = init_shapes.get(B) or value_shapes.get(B)
    out_shape = value_shapes.get(out)
    if not A_shape or not B_shape or not out_shape:
        return 0
    # transA / transB attrs
    transA = transB = 0
    for a in node.attribute:
        if a.name == "transA":
            transA = a.i
        elif a.name == "transB":
            transB = a.i
    M = A_shape[-2] if not transA else A_shape[-1]
    K = A_shape[-1] if not transA else A_shape[-2]
    N = B_shape[-1] if not transB else B_shape[-2]
    # batch dims
    batch = _prod(out_shape[:-2]) if len(out_shape) > 2 else 1
    return batch * M * N * K


def _elementwise_ops(node, value_shapes):
    """Mul/Add/Sub etc.: 1 op por elemento do output."""
    out = node.output[0]
    s = value_shapes.get(out)
    return _prod(s) if s else 0


def profile(model_path: Path, input_shapes: dict[str, list[int]]) -> dict:
    """Retorna dict com macs, flops, macs_per_op, params, etc."""
    m = onnx.load(str(model_path))
    _set_input_shapes(m, input_shapes)
    # Limpa value_info pra forçar reinferencia
    while len(m.graph.value_info) > 0:
        m.graph.value_info.pop()
    try:
        m_inferred = shape_inference.infer_shapes(m, strict_mode=False, data_prop=True)
    except Exception:
        m_inferred = m

    # Index shapes
    value_shapes: dict[str, list[int]] = {}
    for vi in list(m_inferred.graph.input) + list(m_inferred.graph.output) + list(m_inferred.graph.value_info):
        s = _shape_of(vi)
        if s is not None:
            value_shapes[vi.name] = s

    init_shapes: dict[str, list[int]] = {}
    n_params = 0
    for init in m_inferred.graph.initializer:
        init_shapes[init.name] = list(init.dims)
        n_params += _prod(list(init.dims))

    macs_total = 0
    macs_by_op: dict[str, int] = defaultdict(int)
    for node in m_inferred.graph.node:
        op = node.op_type
        macs = 0
        if op in ("Conv", "ConvTranspose"):
            macs = _conv_macs(node, value_shapes, init_shapes)
        elif op == "MatMul":
            macs = _matmul_macs(node, value_shapes, init_shapes)
        elif op == "Gemm":
            macs = _gemm_macs(node, value_shapes, init_shapes)
        elif op in ("Mul", "Add", "Sub", "Div"):
            macs = _elementwise_ops(node, value_shapes) // 2  # nao e MAC, conta como FLOP/2
        macs_total += int(macs)
        if macs:
            macs_by_op[op] += int(macs)

    return {
        "macs": macs_total,
        "flops": macs_total * 2,
        "macs_M": macs_total / 1e6,
        "flops_M": macs_total * 2 / 1e6,
        "macs_by_op": dict(macs_by_op),
        "n_params": n_params,
    }


def get_input_shapes(cfg) -> dict[str, list[int]]:
    shapes = {}
    for name, p in zip(cfg.input_names, cfg.abs_inputs()):
        a = np.load(p, mmap_mode="r")
        s = list(a.shape)
        s[0] = 1
        if len(s) == 2:
            s = [1] + list(s[1:]) + [1]
        else:
            s = [1] + list(s[1:])
        shapes[name] = s
    return shapes


def variants_for(task: str) -> list[Path]:
    cfg = CONFIG_MAP[task]
    base = cfg.abs_onnx()
    out = [base]
    for suf in ("_fp16.onnx", "_int8.onnx"):
        p = base.with_name(base.stem + suf)
        if p.exists():
            out.append(p)
    return out


def main() -> int:
    print("== Calculando MACs/FLOPs (manual) ==\n")
    rows: list[dict] = []
    by_filename: dict[str, dict] = {}

    for task, cfg in CONFIG_MAP.items():
        shapes = get_input_shapes(cfg)
        for onnx_path in variants_for(task):
            try:
                p = profile(onnx_path, shapes)
                size_mb = onnx_path.stat().st_size / 1e6
                row = {
                    "task": task, "family": cfg.family,
                    "onnx_file": onnx_path.name,
                    "size_mb": round(size_mb, 3),
                    "macs": p["macs"],
                    "flops": p["flops"],
                    "macs_M": round(p["macs_M"], 3),
                    "flops_M": round(p["flops_M"], 3),
                    "n_params": p["n_params"],
                    "macs_by_op_json": json.dumps(p["macs_by_op"]),
                }
                rows.append(row)
                by_filename[onnx_path.name] = row
                top_op = max(p["macs_by_op"].items(), key=lambda x: x[1], default=("-", 0))
                print(f"[ {task:30s} ] {onnx_path.name:50s} "
                      f"{p['macs_M']:7.2f} M MACs  ({top_op[0]} dominante: "
                      f"{100*top_op[1]/max(p['macs'],1):.0f}%)")
            except Exception as e:
                print(f"[ {task} ] {onnx_path.name}: ERRO {e}")
                rows.append({"task": task, "onnx_file": onnx_path.name, "error": str(e)})

    summary_dir = RESULTS_ROOT / "_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    csv_path = summary_dir / "model_complexity.csv"
    if rows:
        keys = sorted({k for r in rows for k in r.keys()})
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    print(f"\n[ok] {csv_path}")

    # Atualiza metrics.json
    print("\n== Atualizando metrics.json ==")
    n = 0
    for mj in RESULTS_ROOT.rglob("metrics.json"):
        if "_summary" in mj.parts:
            continue
        try:
            with mj.open() as f:
                m = json.load(f)
            model = m.get("model") or {}
            fname = model.get("onnx_file")
            if fname and fname in by_filename:
                src = by_filename[fname]
                model["macs"] = src["macs"]
                model["flops"] = src["flops"]
                model["macs_M"] = src["macs_M"]
                model["flops_M"] = src["flops_M"]
                m["model"] = model
                with mj.open("w") as f:
                    json.dump(m, f, indent=2, default=str)
                n += 1
        except Exception as e:
            print(f"  [warn] {mj}: {e}")
    print(f"[ok] {n} metrics.json atualizados")
    return 0


if __name__ == "__main__":
    sys.exit(main())
