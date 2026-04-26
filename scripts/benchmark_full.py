#!/usr/bin/env python3
"""Benchmark completo BRACIS-2026 na Jetson Orin Nano Super.

Para cada combinacao (modelo x config) coleta:
- Latencia: mean/std/min/max/P50/P90/P95/P99/P999/jitter/FPS
- Acuracia: Top-1, Top-3, F1 macro/weighted, Precision/Recall, per-class, confusion matrix
- Recursos: CPU%, RAM, GPU%, temperatura (cpu/gpu/tj), tegrastats
- Energia: VDD_IN (mean/peak/p95) + energia por inferencia (mJ)
- Tamanho: arquivo em disco, n_params, cold-start time

Saida em benchmark_results/<task>/<config>/:
  metrics.json, metrics.csv, latencies_raw.npy, predictions.npy
  power_profile.png, latency_distribution.png, latency_timeseries.png,
  confusion_matrix.png (se labels), per_class_accuracy.png (se labels)

Uso (na Jetson):
    python3 scripts/benchmark_full.py
    python3 scripts/benchmark_full.py --task cnn_optimized
    python3 scripts/benchmark_full.py --runs 200 --warmup 30
    python3 scripts/benchmark_full.py --configs fp32_cuda,fp16_trt,int8_trt
"""
from __future__ import annotations
import argparse
import csv
import gc
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_lib import CONFIG_MAP, RUN_CONFIGS, ModelConfig, RunConfig, load_inputs, load_labels, ROOT, MAFAULDA_CLASSES
from bench_metrics import TegraMonitor, latency_stats
from bench_plots import (
    plot_latency_distribution, plot_latency_timeseries, plot_power_profile,
    plot_confusion_matrix, plot_per_class_accuracy,
)


RESULTS_DIR = ROOT / "benchmark_results"
TRT_CACHE_DIR = ROOT / "trt_cache"
TRT_CACHE_DIR.mkdir(parents=True, exist_ok=True)


# Configs sabidamente problematicas/incompativeis - PULA pra evitar travamento.
# Cada entrada: (task, config). Justificativa documentada para o paper.
# Atualizado: apos quantizacao "conv-only" (excluindo SE+Gemm/MatMul),
# todos os engines INT8 (.engine) compilam OK. ORT TRT EP int8 tambem deve funcionar.
SKIP_PAIRS: set[tuple[str, str]] = {
    # KAN: Cast layer no kan_hidden nao suporta FP16 puro no ORT CUDA EP
    ("cnn_kan_interpretability", "fp16_cuda"),
    ("cnn_kan_kd", "fp16_cuda"),
    ("mobilenet_v3_kan", "fp16_cuda"),
}


# ---------- Path helpers para variantes quantizadas ----------

def fp16_onnx(cfg: ModelConfig) -> Path:
    p = cfg.abs_onnx()
    return p.with_name(p.stem + "_fp16.onnx")


def int8_onnx(cfg: ModelConfig) -> Path:
    p = cfg.abs_onnx()
    return p.with_name(p.stem + "_int8.onnx")


def engine_path(cfg: ModelConfig, precision: str) -> Path:
    p = cfg.abs_onnx()
    return p.with_name(p.stem + f"_{precision}.engine")


# ---------- Build ORT session ----------

def build_ort_session(cfg: ModelConfig, run_cfg: RunConfig):
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = 6  # 6 cores Cortex-A78AE
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    # Decide ONNX path conforme precision
    if run_cfg.precision == "fp16" and run_cfg.provider == "cuda":
        onnx_path = fp16_onnx(cfg)
        if not onnx_path.exists():
            # cnn_original e cnn_kan_kd ja sao FP16 nativos (exportados do TF)
            onnx_path = cfg.abs_onnx()
            print(f"  [info] FP16 ONNX nao gerado para {cfg.task}; usando original (provavelmente ja FP16 nativo)")
    elif run_cfg.precision == "int8" and run_cfg.provider == "trt":
        onnx_path = int8_onnx(cfg)
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX INT8 nao gerado: {onnx_path}")
    else:
        onnx_path = cfg.abs_onnx()

    # Provider list
    if run_cfg.provider == "cpu":
        providers = ["CPUExecutionProvider"]
    elif run_cfg.provider == "cuda":
        providers = [
            ("CUDAExecutionProvider", {
                "device_id": 0,
                "arena_extend_strategy": "kNextPowerOfTwo",
                "cudnn_conv_algo_search": "EXHAUSTIVE",
                "do_copy_in_default_stream": True,
            }),
            "CPUExecutionProvider",
        ]
    elif run_cfg.provider == "trt":
        cache_subdir = TRT_CACHE_DIR / f"{cfg.task}_{run_cfg.name}"
        cache_subdir.mkdir(parents=True, exist_ok=True)
        trt_opts: dict = {
            "device_id": 0,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(cache_subdir),
            "trt_max_workspace_size": 2 * 1024 * 1024 * 1024,  # 2GB
            "trt_dump_subgraphs": False,
        }
        if run_cfg.precision == "fp16":
            trt_opts["trt_fp16_enable"] = True
        elif run_cfg.precision == "int8":
            trt_opts["trt_int8_enable"] = True
            trt_opts["trt_fp16_enable"] = True  # fallback FP16 p/ ops sem QDQ
        providers = [
            ("TensorrtExecutionProvider", trt_opts),
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]
    else:
        raise ValueError(f"provider invalido: {run_cfg.provider}")

    sess = ort.InferenceSession(str(onnx_path), sess_opts, providers=providers)
    actual_provider = sess.get_providers()[0]
    return sess, onnx_path, actual_provider


# ---------- TRT engine standalone runner (via polygraphy) ----------

class TrtEngineRunner:
    """Wrapper sobre polygraphy.backend.trt para .engine standalone."""

    def __init__(self, engine_file: Path, input_names: list[str]):
        from polygraphy.backend.trt import EngineFromBytes, TrtRunner

        with open(engine_file, "rb") as f:
            buf = f.read()
        self._engine = EngineFromBytes(buf)
        self._runner = TrtRunner(self._engine)
        self._runner.activate()
        self.input_names = input_names

    def run(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return self._runner.infer(feed)

    def close(self):
        try:
            self._runner.deactivate()
        except Exception:
            pass


# ---------- Inference adapter ----------

def run_inference_loop(infer_fn, feeds: list[dict], n_runs: int, warmup: int) -> tuple[np.ndarray, list]:
    """Roda warmup + n_runs. feeds[i] e usado em ordem ciclica."""
    # Warmup
    for i in range(warmup):
        infer_fn(feeds[i % len(feeds)])

    # Bench
    latencies = np.empty(n_runs, dtype=np.float64)
    for i in range(n_runs):
        t0 = time.perf_counter_ns()
        infer_fn(feeds[i % len(feeds)])
        latencies[i] = (time.perf_counter_ns() - t0) / 1e6  # ms
    return latencies, []


# ---------- Acuracia ----------

def compute_accuracy_full(infer_fn, cfg: ModelConfig, batch_arrays: list[np.ndarray],
                           y_true: np.ndarray) -> dict:
    """Roda inferencia em todas as amostras do test set, calcula metricas."""
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score,
    )
    n = batch_arrays[0].shape[0]
    preds = np.empty(n, dtype=np.int64)
    top3_correct = 0
    for i in range(n):
        feed = {name: arr[i:i+1] for name, arr in zip(cfg.input_names, batch_arrays)}
        out = infer_fn(feed)
        # out pode ser dict (TrtRunner) ou list (ORT)
        if isinstance(out, dict):
            logits = next(iter(out.values()))
        else:
            logits = out[0]
        logits = np.asarray(logits).reshape(-1)
        preds[i] = int(np.argmax(logits))
        # Top-3
        top3 = np.argpartition(logits, -3)[-3:]
        if int(y_true[i]) in top3:
            top3_correct += 1

    return {
        "predictions": preds,
        "accuracy_top1": float(accuracy_score(y_true, preds)),
        "accuracy_top3": float(top3_correct / n),
        "f1_macro": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, preds, average="macro", zero_division=0)),
    }


# ---------- Modelo info estatico ----------

def model_info(onnx_path: Path) -> dict:
    import onnx
    m = onnx.load(str(onnx_path))
    n_params = 0
    dtype_counter: dict[int, int] = {}
    DTYPE_NAME = {1: "float32", 10: "float16", 6: "int32", 7: "int64",
                  3: "int8", 2: "uint8", 11: "double"}
    for init in m.graph.initializer:
        sz = 1
        for d in init.dims:
            sz *= d
        n_params += sz
        dtype_counter[init.data_type] = dtype_counter.get(init.data_type, 0) + sz
    # Tipo dominante dos pesos
    if dtype_counter:
        dominant = max(dtype_counter.items(), key=lambda x: x[1])
        weight_dtype = DTYPE_NAME.get(dominant[0], f"type_{dominant[0]}")
    else:
        weight_dtype = "unknown"
    return {
        "onnx_file": onnx_path.name,
        "size_bytes": onnx_path.stat().st_size,
        "size_mb": onnx_path.stat().st_size / 1e6,
        "n_params": n_params,
        "weight_dtype_dominant": weight_dtype,
        "ir_version": m.ir_version,
        "opset": [(op.domain or "ai.onnx", op.version) for op in m.opset_import],
    }


# ---------- Bench de uma config ----------

def benchmark_one(cfg: ModelConfig, run_cfg: RunConfig, n_runs: int, warmup: int,
                  out_dir: Path, do_accuracy: bool = True,
                  feeds_in_loop: int = 32) -> dict:
    """Executa benchmark de 1 (modelo, config). Salva tudo em out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'#'*78}\n# {cfg.task} / {run_cfg.name}\n# {run_cfg.description}\n{'#'*78}", flush=True)

    # Carrega arrays uma vez
    arrays_full = load_inputs(cfg)        # cada (1000, ...)
    n_total = arrays_full[0].shape[0]
    y_true = load_labels(cfg)             # pode ser None

    # Pool de feeds (ciclico) - usa primeiras `feeds_in_loop` amostras
    feeds: list[dict[str, np.ndarray]] = []
    pool_size = min(feeds_in_loop, n_total)
    for i in range(pool_size):
        feed = {name: arr[i:i+1] for name, arr in zip(cfg.input_names, arrays_full)}
        feeds.append(feed)

    metrics: dict = {
        "task": cfg.task,
        "family": cfg.family,
        "config": run_cfg.name,
        "backend": run_cfg.backend,
        "precision": run_cfg.precision,
        "provider": run_cfg.provider,
        "description": run_cfg.description,
        "n_runs": n_runs,
        "warmup": warmup,
        "n_total_samples": int(n_total),
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "machine": platform.machine(),
            "n_cpu": os.cpu_count(),
        },
    }

    # ---- Build runner ----
    cold_t0 = time.perf_counter_ns()
    infer_fn = None
    onnx_used: Optional[Path] = None
    runner = None
    try:
        if run_cfg.backend == "ort":
            sess, onnx_used, actual_prov = build_ort_session(cfg, run_cfg)
            output_names = [o.name for o in sess.get_outputs()]
            metrics["ort_actual_provider"] = actual_prov
            metrics["model"] = model_info(onnx_used)

            def _ort_run(feed):
                return sess.run(output_names, feed)

            infer_fn = _ort_run

        elif run_cfg.backend == "trt_engine":
            eng = engine_path(cfg, run_cfg.precision)
            if not eng.exists():
                raise FileNotFoundError(f"engine nao existe: {eng} (rode build_trt_engines.py)")
            runner = TrtEngineRunner(eng, cfg.input_names)
            metrics["model"] = {
                "onnx_file": eng.name,
                "size_bytes": eng.stat().st_size,
                "size_mb": eng.stat().st_size / 1e6,
                "n_params": None,
                "engine": True,
            }

            def _trt_run(feed):
                return runner.run(feed)

            infer_fn = _trt_run
        else:
            raise ValueError(run_cfg.backend)

        # Cold start: primeira inferencia
        infer_fn(feeds[0])
        metrics["cold_start_ms"] = (time.perf_counter_ns() - cold_t0) / 1e6

        # ---- Bench com tegrastats ----
        log_path = out_dir / "tegrastats.log"
        monitor = TegraMonitor(interval_ms=100, log_path=log_path)
        monitor.start()
        try:
            latencies, _ = run_inference_loop(infer_fn, feeds, n_runs, warmup)
        finally:
            monitor.stop()

        # Salva latencias raw
        np.save(out_dir / "latencies_raw.npy", latencies)
        metrics["latency"] = latency_stats(latencies)
        metrics["throughput"] = {
            "fps": metrics["latency"]["fps"],
            "samples_per_s": metrics["latency"]["fps"],
        }

        # Agrega tegrastats
        agg = monitor.aggregate()
        metrics["resources"] = agg

        # Energia/inferencia (mJ): power (W) * latency (s) * 1000
        if agg:
            avg_power_w = agg["power_mw_mean"] / 1000.0
            avg_latency_s = metrics["latency"]["mean_ms"] / 1000.0
            metrics["energy_per_inference_mJ"] = float(avg_power_w * avg_latency_s * 1000.0)
            metrics["fps_per_watt"] = float(metrics["latency"]["fps"] / avg_power_w) if avg_power_w > 0 else 0.0

        # Plots de latencia + energia
        plot_latency_distribution(latencies, out_dir / "latency_distribution.png",
                                   title=f"{cfg.task} / {run_cfg.name}  (n={n_runs})")
        plot_latency_timeseries(latencies, out_dir / "latency_timeseries.png",
                                 title=f"{cfg.task} / {run_cfg.name}")
        arrs = monitor.to_arrays()
        if arrs:
            plot_power_profile(arrs["ts"], arrs["vdd_in_mw"],
                               out_dir / "power_profile.png",
                               cpu_gpu_mw=arrs.get("vdd_cpu_gpu_cv_mw"),
                               soc_mw=arrs.get("vdd_soc_mw"),
                               title=f"{cfg.task} / {run_cfg.name}")

        # ---- Acuracia (em todas as 1000 amostras) ----
        if do_accuracy and y_true is not None:
            print(f"  -> avaliando acuracia em {n_total} amostras...", flush=True)
            acc = compute_accuracy_full(infer_fn, cfg, arrays_full, y_true)
            preds = acc.pop("predictions")
            np.save(out_dir / "predictions.npy", preds)
            metrics["accuracy"] = acc
            # Plots de classificacao
            plot_confusion_matrix(y_true, preds, out_dir / "confusion_matrix.png",
                                   class_names=MAFAULDA_CLASSES,
                                   title=f"Confusion Matrix - {cfg.task}/{run_cfg.name}")
            plot_per_class_accuracy(y_true, preds, out_dir / "per_class_accuracy.png",
                                     class_names=MAFAULDA_CLASSES,
                                     title=f"Per-class Accuracy - {cfg.task}/{run_cfg.name}")
        else:
            metrics["accuracy"] = None

        metrics["status"] = "ok"

    except Exception as e:
        import traceback
        metrics["status"] = "error"
        metrics["error"] = str(e)
        metrics["traceback"] = traceback.format_exc()
        print(f"\n[ERRO] {cfg.task}/{run_cfg.name}: {e}", flush=True)
        traceback.print_exc()

    finally:
        if runner is not None:
            try:
                runner.close()
            except Exception:
                pass
        gc.collect()

    # Salva JSON + CSV
    with (out_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2, default=str)
    write_csv_row(out_dir / "metrics.csv", metrics)
    print(f"  -> salvo em: {out_dir}", flush=True)
    return metrics


def write_csv_row(path: Path, m: dict) -> None:
    """Escreve uma linha resumida em CSV (1 linha por config)."""
    lat = m.get("latency", {}) or {}
    res = m.get("resources", {}) or {}
    acc = m.get("accuracy", {}) or {}
    model = m.get("model", {}) or {}
    row = {
        "task": m.get("task"),
        "family": m.get("family"),
        "config": m.get("config"),
        "backend": m.get("backend"),
        "precision": m.get("precision"),
        "provider": m.get("provider"),
        "ort_actual_provider": m.get("ort_actual_provider", ""),
        "status": m.get("status"),
        "error": m.get("error", ""),
        "model_size_mb": model.get("size_mb"),
        "n_params": model.get("n_params"),
        "cold_start_ms": m.get("cold_start_ms"),
        "lat_mean_ms": lat.get("mean_ms"),
        "lat_std_ms": lat.get("std_ms"),
        "lat_min_ms": lat.get("min_ms"),
        "lat_p50_ms": lat.get("p50_ms"),
        "lat_p90_ms": lat.get("p90_ms"),
        "lat_p95_ms": lat.get("p95_ms"),
        "lat_p99_ms": lat.get("p99_ms"),
        "lat_p999_ms": lat.get("p999_ms"),
        "jitter_p99_p50_ms": lat.get("jitter_p99_p50_ms"),
        "fps": lat.get("fps"),
        "power_mw_mean": res.get("power_mw_mean"),
        "power_mw_peak": res.get("power_mw_peak"),
        "power_mw_p95": res.get("power_mw_p95"),
        "energy_per_inference_mJ": m.get("energy_per_inference_mJ"),
        "fps_per_watt": m.get("fps_per_watt"),
        "cpu_pct_mean": res.get("cpu_pct_mean"),
        "gpu_pct_mean": res.get("gpu_pct_mean"),
        "gpu_pct_peak": res.get("gpu_pct_peak"),
        "ram_mb_peak": res.get("ram_mb_peak"),
        "temp_cpu_max_C": (res.get("temp_max_C") or {}).get("cpu"),
        "temp_gpu_max_C": (res.get("temp_max_C") or {}).get("gpu"),
        "temp_tj_max_C": (res.get("temp_max_C") or {}).get("tj"),
        "accuracy_top1": acc.get("accuracy_top1"),
        "accuracy_top3": acc.get("accuracy_top3"),
        "f1_macro": acc.get("f1_macro"),
        "f1_weighted": acc.get("f1_weighted"),
        "precision_macro": acc.get("precision_macro"),
        "recall_macro": acc.get("recall_macro"),
    }
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)


# ---------- Main ----------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all", help="all ou nome do modelo")
    ap.add_argument("--configs", default="all",
                    help="csv ou 'all' (ex: fp32_cpu,fp16_trt,int8_trt)")
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--no-accuracy", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="pular configs ja completas (metrics.json com status=ok)")
    ap.add_argument("--no-skip-blacklist", action="store_true",
                    help="ignorar SKIP_PAIRS (rodar todas mesmo as conhecidamente quebradas)")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = ap.parse_args()

    # Resolve tasks
    if args.task == "all":
        tasks = list(CONFIG_MAP.keys())
    elif args.task in CONFIG_MAP:
        tasks = [args.task]
    else:
        print(f"[!] task invalida: {args.task}", file=sys.stderr)
        return 2

    # Resolve run configs
    all_run_names = [rc.name for rc in RUN_CONFIGS]
    if args.configs == "all":
        wanted = all_run_names
    else:
        wanted = [c.strip() for c in args.configs.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in all_run_names]
        if unknown:
            print(f"[!] configs desconhecidas: {unknown}\nDisponiveis: {all_run_names}", file=sys.stderr)
            return 2
    runs = [rc for rc in RUN_CONFIGS if rc.name in wanted]

    results_root = Path(args.results_dir)
    results_root.mkdir(parents=True, exist_ok=True)

    print(f"\nBenchmark BRACIS-2026 - Jetson Orin Nano Super")
    print(f"Tasks ({len(tasks)}): {tasks}")
    print(f"Configs ({len(runs)}): {[rc.name for rc in runs]}")
    print(f"Runs/warmup: {args.runs}/{args.warmup}")
    print(f"Output: {results_root}\n")

    t0 = time.time()
    all_results = []
    n_skipped_existing = 0
    n_skipped_blacklist = 0
    for task in tasks:
        cfg = CONFIG_MAP[task]
        for run_cfg in runs:
            # Skip blacklist
            if not args.no_skip_blacklist and (task, run_cfg.name) in SKIP_PAIRS:
                print(f"\n[SKIP-BLACKLIST] {task}/{run_cfg.name} (incompativel conhecido)", flush=True)
                n_skipped_blacklist += 1
                continue
            out = results_root / task / run_cfg.name
            # Resume: skip se ja existe metrics.json com status=ok
            mj = out / "metrics.json"
            if args.resume and mj.exists():
                try:
                    with mj.open() as f:
                        prev = json.load(f)
                    if prev.get("status") == "ok":
                        print(f"\n[SKIP-RESUME] {task}/{run_cfg.name} (ja completo)", flush=True)
                        all_results.append(prev)
                        n_skipped_existing += 1
                        continue
                except Exception:
                    pass
            r = benchmark_one(cfg, run_cfg, args.runs, args.warmup, out,
                              do_accuracy=not args.no_accuracy)
            all_results.append(r)
    if n_skipped_existing or n_skipped_blacklist:
        print(f"\n[INFO] Skipped: {n_skipped_existing} (resume) + {n_skipped_blacklist} (blacklist)")

    # Sumario console
    print(f"\n\n{'='*100}")
    print(f"SUMARIO ({time.time()-t0:.1f}s total)")
    print(f"{'='*100}")
    h = ("task", "config", "status", "lat_mean_ms", "fps", "acc_top1",
         "power_mw", "energy_mJ", "fps/W", "size_mb")
    print(f"{h[0]:<26} {h[1]:<22} {h[2]:<6} {h[3]:>12} {h[4]:>10} "
          f"{h[5]:>10} {h[6]:>9} {h[7]:>10} {h[8]:>9} {h[9]:>9}")
    for r in all_results:
        lat = r.get("latency") or {}
        acc = r.get("accuracy") or {}
        res = r.get("resources") or {}
        model = r.get("model") or {}
        print(
            f"{r['task']:<26} {r['config']:<22} {r['status']:<6} "
            f"{(lat.get('mean_ms') or 0):>12.3f} {(lat.get('fps') or 0):>10.1f} "
            f"{(acc.get('accuracy_top1') or 0):>10.4f} "
            f"{(res.get('power_mw_mean') or 0):>9.0f} "
            f"{(r.get('energy_per_inference_mJ') or 0):>10.3f} "
            f"{(r.get('fps_per_watt') or 0):>9.2f} "
            f"{(model.get('size_mb') or 0):>9.2f}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
