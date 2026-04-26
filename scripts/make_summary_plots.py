#!/usr/bin/env python3
"""Gera plots consolidados a partir de benchmark_results/ apos benchmark_full.py.

Saidas em benchmark_results/_summary/:
  consolidated.csv             - tabela master (todas linhas)
  pareto_latency_accuracy.png  - frente Pareto latencia x acuracia
  pareto_energy_accuracy.png   - frente Pareto energia/inf x acuracia
  efficiency_fps_per_watt.png  - ranking FPS/Watt
  quantization_impact.png      - acuracia FP32 vs FP16 vs INT8 por modelo
  size_vs_accuracy.png         - tradeoff tamanho x acuracia
  latency_by_config.png        - latencia agrupada por config (boxplot)
  power_by_config.png          - potencia media por config
  summary_table.md             - tabela markdown pronta p/ paper
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import seaborn as sns
    sns.set_theme(context="paper", style="whitegrid", palette="deep")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_lib import ROOT


def load_all(results_root: Path) -> pd.DataFrame:
    """Le todos os metrics.json/csv de cada subpasta."""
    rows = []
    for task_dir in sorted(results_root.iterdir()):
        if not task_dir.is_dir() or task_dir.name.startswith("_"):
            continue
        for cfg_dir in sorted(task_dir.iterdir()):
            csv_p = cfg_dir / "metrics.csv"
            if not csv_p.exists():
                continue
            with csv_p.open() as f:
                for r in csv.DictReader(f):
                    rows.append(r)
    if not rows:
        raise SystemExit("Nenhum metrics.csv encontrado em benchmark_results/")
    df = pd.DataFrame(rows)
    # Converte numericos
    for c in df.columns:
        if c in ("task", "family", "config", "backend", "precision",
                 "provider", "ort_actual_provider", "status", "error"):
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def plot_pareto_latency_accuracy(df: pd.DataFrame, out: Path) -> None:
    ok = df[df["status"] == "ok"].dropna(subset=["lat_mean_ms", "accuracy_top1"])
    if ok.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=130)
    families = sorted(ok["family"].unique())
    markers = {"baseline": "o", "edge": "s", "kan": "D", "mobilenet": "^"}
    for fam in families:
        sub = ok[ok["family"] == fam]
        ax.scatter(sub["lat_mean_ms"], sub["accuracy_top1"] * 100,
                   s=80, alpha=0.85, marker=markers.get(fam, "o"), label=fam,
                   edgecolor="black", linewidth=0.6)
    # rotular cada ponto
    for _, r in ok.iterrows():
        ax.annotate(f"{r['task'][:6]}/{r['config'][:8]}",
                    (r["lat_mean_ms"], r["accuracy_top1"] * 100),
                    fontsize=6, alpha=0.7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Latencia media (ms)  ←  melhor")
    ax.set_ylabel("Acuracia Top-1 (%)  →  melhor")
    ax.set_title("Pareto: Latencia x Acuracia (Jetson Orin Nano Super)")
    ax.legend(title="familia", loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_pareto_energy_accuracy(df: pd.DataFrame, out: Path) -> None:
    ok = df[df["status"] == "ok"].dropna(
        subset=["energy_per_inference_mJ", "accuracy_top1"])
    if ok.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=130)
    families = sorted(ok["family"].unique())
    markers = {"baseline": "o", "edge": "s", "kan": "D", "mobilenet": "^"}
    for fam in families:
        sub = ok[ok["family"] == fam]
        ax.scatter(sub["energy_per_inference_mJ"], sub["accuracy_top1"] * 100,
                   s=80, alpha=0.85, marker=markers.get(fam, "o"), label=fam,
                   edgecolor="black", linewidth=0.6)
    for _, r in ok.iterrows():
        ax.annotate(f"{r['task'][:6]}/{r['config'][:8]}",
                    (r["energy_per_inference_mJ"], r["accuracy_top1"] * 100),
                    fontsize=6, alpha=0.7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Energia / inferencia (mJ)  ←  melhor")
    ax.set_ylabel("Acuracia Top-1 (%)  →  melhor")
    ax.set_title("Pareto: Energia x Acuracia")
    ax.legend(title="familia", loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_efficiency_fps_per_watt(df: pd.DataFrame, out: Path) -> None:
    ok = df[df["status"] == "ok"].dropna(subset=["fps_per_watt"]).copy()
    if ok.empty:
        return
    ok["label"] = ok["task"] + "\n" + ok["config"]
    ok = ok.sort_values("fps_per_watt", ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(5, 0.32 * len(ok))), dpi=130)
    ax.barh(ok["label"], ok["fps_per_watt"], color="#1f77b4", alpha=0.85,
            edgecolor="black", linewidth=0.5)
    for i, v in enumerate(ok["fps_per_watt"]):
        ax.text(v, i, f" {v:.1f}", va="center", fontsize=8)
    ax.set_xlabel("FPS / Watt  →  melhor")
    ax.set_title("Eficiencia energetica (Jetson Orin Nano Super)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_quantization_impact(df: pd.DataFrame, out: Path) -> None:
    """Compara acuracia FP32 vs FP16 vs INT8 por modelo."""
    ok = df[df["status"] == "ok"].dropna(subset=["accuracy_top1"]).copy()
    if ok.empty:
        return
    # representa cada (task, precision) com a melhor acuracia
    grouped = ok.groupby(["task", "precision"])["accuracy_top1"].max().reset_index()
    pv = grouped.pivot(index="task", columns="precision", values="accuracy_top1")
    cols = [c for c in ["fp32", "fp16", "int8"] if c in pv.columns]
    pv = pv[cols] * 100
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=130)
    pv.plot(kind="bar", ax=ax, edgecolor="black", linewidth=0.5, alpha=0.9)
    ax.set_ylabel("Acuracia Top-1 (%)")
    ax.set_title("Impacto da quantizacao por modelo")
    ax.set_xlabel("")
    ax.legend(title="precision", loc="lower right")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    ax.set_ylim(0, 105)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f", fontsize=7, padding=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_size_vs_accuracy(df: pd.DataFrame, out: Path) -> None:
    ok = df[df["status"] == "ok"].dropna(subset=["model_size_mb", "accuracy_top1"])
    if ok.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=130)
    families = sorted(ok["family"].unique())
    markers = {"baseline": "o", "edge": "s", "kan": "D", "mobilenet": "^"}
    for fam in families:
        sub = ok[ok["family"] == fam]
        ax.scatter(sub["model_size_mb"], sub["accuracy_top1"] * 100,
                   s=80, alpha=0.85, marker=markers.get(fam, "o"), label=fam,
                   edgecolor="black", linewidth=0.6)
    ax.set_xlabel("Tamanho do modelo em disco (MB)")
    ax.set_ylabel("Acuracia Top-1 (%)")
    ax.set_title("Tamanho do modelo x Acuracia")
    ax.legend(title="familia", loc="lower right")
    ax.set_xscale("log")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_latency_by_config(df: pd.DataFrame, out: Path) -> None:
    ok = df[df["status"] == "ok"].dropna(subset=["lat_mean_ms"])
    if ok.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=130)
    cfgs = sorted(ok["config"].unique())
    data = [ok[ok["config"] == c]["lat_mean_ms"].values for c in cfgs]
    # matplotlib < 3.9 usa 'labels'; >= 3.9 usa 'tick_labels'
    try:
        bp = ax.boxplot(data, tick_labels=cfgs, patch_artist=True, widths=0.6)
    except TypeError:
        bp = ax.boxplot(data, labels=cfgs, patch_artist=True, widths=0.6)
    for patch in bp["boxes"]:
        patch.set_facecolor("#1f77b4")
        patch.set_alpha(0.6)
    ax.set_ylabel("Latencia media (ms)")
    ax.set_title("Distribuicao de latencia por config (todos modelos)")
    ax.set_xticklabels(cfgs, rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_power_by_config(df: pd.DataFrame, out: Path) -> None:
    ok = df[df["status"] == "ok"].dropna(subset=["power_mw_mean"])
    if ok.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=130)
    grouped = ok.groupby("config")["power_mw_mean"].mean().sort_values()
    ax.bar(grouped.index, grouped.values / 1000.0, edgecolor="black",
           color="#ff7f0e", alpha=0.85)
    for i, v in enumerate(grouped.values / 1000.0):
        ax.text(i, v, f" {v:.2f} W", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Potencia media (W)")
    ax.set_title("Consumo medio por config (VDD_IN)")
    ax.set_xticklabels(grouped.index, rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def load_power_sweep(results_root: Path) -> pd.DataFrame:
    """Le _power_sweep/<mode>/<task>/<config>/metrics.csv."""
    sweep_root = results_root / "_power_sweep"
    if not sweep_root.exists():
        return pd.DataFrame()
    rows = []
    for mode_dir in sorted(sweep_root.iterdir()):
        if not mode_dir.is_dir():
            continue
        mode_name = mode_dir.name
        for task_dir in sorted(mode_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            for cfg_dir in sorted(task_dir.iterdir()):
                csv_p = cfg_dir / "metrics.csv"
                if not csv_p.exists():
                    continue
                with csv_p.open() as f:
                    for r in csv.DictReader(f):
                        r["power_mode"] = mode_name
                        rows.append(r)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c in ("task", "family", "config", "backend", "precision",
                 "provider", "ort_actual_provider", "status", "error", "power_mode"):
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def plot_power_sweep_fps(df_sweep: pd.DataFrame, out: Path) -> None:
    if df_sweep.empty:
        return
    ok = df_sweep[df_sweep["status"] == "ok"]
    if ok.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5), dpi=130)
    modes_order = ["15W", "25W", "MAXN_SUPER"]
    tasks = sorted(ok["task"].unique())
    for task in tasks:
        sub = ok[ok["task"] == task].copy()
        sub["mode_idx"] = sub["power_mode"].map(lambda m: modes_order.index(m)
                                                 if m in modes_order else -1)
        sub = sub.sort_values("mode_idx")
        ax.plot(np.asarray(sub["power_mode"]), np.asarray(sub["fps"]),
                "o-", label=task, lw=1.8, ms=7)
    ax.set_xlabel("Power Mode")
    ax.set_ylabel("FPS")
    ax.set_title("FPS vs Power Mode (fp16_trt)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best", ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_power_sweep_energy(df_sweep: pd.DataFrame, out: Path) -> None:
    if df_sweep.empty:
        return
    ok = df_sweep[df_sweep["status"] == "ok"]
    if ok.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=130)
    modes_order = ["15W", "25W", "MAXN_SUPER"]
    tasks = sorted(ok["task"].unique())
    for task in tasks:
        sub = ok[ok["task"] == task].copy()
        sub["mode_idx"] = sub["power_mode"].map(lambda m: modes_order.index(m)
                                                 if m in modes_order else -1)
        sub = sub.sort_values("mode_idx")
        axes[0].plot(np.asarray(sub["power_mode"]),
                     np.asarray(sub["power_mw_mean"])/1000.0,
                     "o-", label=task, lw=1.8, ms=7)
        axes[1].plot(np.asarray(sub["power_mode"]),
                     np.asarray(sub["fps_per_watt"]),
                     "o-", label=task, lw=1.8, ms=7)
    axes[0].set_ylabel("Potencia media (W)")
    axes[0].set_title("Consumo de potencia por power mode")
    axes[1].set_ylabel("FPS / Watt")
    axes[1].set_title("Eficiencia energetica por power mode")
    for ax in axes:
        ax.set_xlabel("Power Mode")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def write_summary_md(df: pd.DataFrame, out: Path) -> None:
    """Tabela markdown formatada para colar no paper."""
    ok = df[df["status"] == "ok"].copy()
    cols = ["task", "config", "model_size_mb", "lat_mean_ms", "lat_p95_ms",
            "fps", "accuracy_top1", "f1_macro", "power_mw_mean",
            "energy_per_inference_mJ", "fps_per_watt"]
    cols = [c for c in cols if c in ok.columns]
    sub = ok[cols].copy()

    # formata
    if "accuracy_top1" in sub:
        sub["accuracy_top1"] = (sub["accuracy_top1"] * 100).round(2)
    if "f1_macro" in sub:
        sub["f1_macro"] = sub["f1_macro"].round(3)
    if "lat_mean_ms" in sub:
        sub["lat_mean_ms"] = sub["lat_mean_ms"].round(3)
    if "lat_p95_ms" in sub:
        sub["lat_p95_ms"] = sub["lat_p95_ms"].round(3)
    if "model_size_mb" in sub:
        sub["model_size_mb"] = sub["model_size_mb"].round(2)
    if "fps" in sub:
        sub["fps"] = sub["fps"].round(1)
    if "power_mw_mean" in sub:
        sub["power_W"] = (sub["power_mw_mean"] / 1000.0).round(2)
        sub = sub.drop(columns=["power_mw_mean"])
    if "energy_per_inference_mJ" in sub:
        sub["energy_per_inference_mJ"] = sub["energy_per_inference_mJ"].round(3)
    if "fps_per_watt" in sub:
        sub["fps_per_watt"] = sub["fps_per_watt"].round(1)

    sub = sub.sort_values(["task", "config"])
    md = "# BRACIS-2026 - Resultados Consolidados (Jetson Orin Nano Super, MAXN_SUPER 25W)\n\n"
    md += sub.to_markdown(index=False)
    md += "\n\n## Coluna explicada\n\n"
    md += "- **lat_mean_ms / lat_p95_ms**: latencia media e P95 (ms)\n"
    md += "- **fps**: throughput (1000 / lat_mean_ms)\n"
    md += "- **accuracy_top1**: acuracia Top-1 em 1000 amostras (%)\n"
    md += "- **power_W**: potencia media VDD_IN (W) durante o benchmark\n"
    md += "- **energy_per_inference_mJ**: power x latency = energia por inferencia\n"
    md += "- **fps_per_watt**: eficiencia energetica (maior = melhor)\n"
    out.write_text(md)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir",
                    default=str(ROOT / "benchmark_results"))
    args = ap.parse_args()
    rdir = Path(args.results_dir)
    summary = rdir / "_summary"
    summary.mkdir(parents=True, exist_ok=True)

    df = load_all(rdir)
    print(f"Linhas carregadas: {len(df)}")
    print(f"Status: {df['status'].value_counts().to_dict()}")

    # consolidated CSV
    df.to_csv(summary / "consolidated.csv", index=False)

    # JSON
    df.to_json(summary / "consolidated.json", orient="records", indent=2)

    # Plots
    plot_pareto_latency_accuracy(df, summary / "pareto_latency_accuracy.png")
    plot_pareto_energy_accuracy(df, summary / "pareto_energy_accuracy.png")
    plot_efficiency_fps_per_watt(df, summary / "efficiency_fps_per_watt.png")
    plot_quantization_impact(df, summary / "quantization_impact.png")
    plot_size_vs_accuracy(df, summary / "size_vs_accuracy.png")
    plot_latency_by_config(df, summary / "latency_by_config.png")
    plot_power_by_config(df, summary / "power_by_config.png")

    # Markdown
    write_summary_md(df, summary / "summary_table.md")

    # Power sweep (se existir)
    df_sweep = load_power_sweep(rdir)
    if not df_sweep.empty:
        df_sweep.to_csv(summary / "power_sweep.csv", index=False)
        plot_power_sweep_fps(df_sweep, summary / "power_sweep_fps.png")
        plot_power_sweep_energy(df_sweep, summary / "power_sweep_energy.png")
        print(f"[OK] Power sweep: {len(df_sweep)} linhas processadas")

    print(f"\n[OK] Sumario gerado em: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
