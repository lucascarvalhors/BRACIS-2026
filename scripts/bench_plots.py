"""Plots por config (latencia, energia, confusao, per-class)."""
from __future__ import annotations
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np

try:
    import seaborn as sns
    sns.set_theme(context="paper", style="whitegrid", palette="deep")
    HAS_SEABORN = True
except Exception:
    HAS_SEABORN = False


def plot_latency_distribution(latencies_ms: np.ndarray, out: Path,
                               title: str = "Latency Distribution") -> None:
    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    ax.hist(latencies_ms, bins=50, edgecolor="black", alpha=0.85)
    p50 = np.percentile(latencies_ms, 50)
    p95 = np.percentile(latencies_ms, 95)
    p99 = np.percentile(latencies_ms, 99)
    for v, lbl, c in [(p50, "P50", "#2ca02c"),
                       (p95, "P95", "#ff7f0e"),
                       (p99, "P99", "#d62728")]:
        ax.axvline(v, color=c, ls="--", lw=1.5, label=f"{lbl}={v:.3f} ms")
    ax.set_xlabel("Latencia (ms)")
    ax.set_ylabel("Frequencia")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_latency_timeseries(latencies_ms: np.ndarray, out: Path,
                             title: str = "Latencia ao longo das iteracoes") -> None:
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=120)
    ax.plot(latencies_ms, lw=0.8, alpha=0.6, label="raw")
    win = max(5, len(latencies_ms) // 20)
    if len(latencies_ms) >= win:
        ma = np.convolve(latencies_ms, np.ones(win) / win, mode="valid")
        ax.plot(np.arange(win - 1, len(latencies_ms)), ma, lw=2, color="#d62728",
                label=f"media movel ({win})")
    ax.set_xlabel("Iteracao")
    ax.set_ylabel("Latencia (ms)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_power_profile(ts: np.ndarray, vdd_in_mw: np.ndarray, out: Path,
                        cpu_gpu_mw: Optional[np.ndarray] = None,
                        soc_mw: Optional[np.ndarray] = None,
                        title: str = "Power Profile (tegrastats)") -> None:
    if ts.size == 0:
        return
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=120)
    ax.plot(ts, vdd_in_mw / 1000.0, lw=1.2, label="VDD_IN (total)")
    if cpu_gpu_mw is not None:
        ax.plot(ts, cpu_gpu_mw / 1000.0, lw=1.0, alpha=0.8, label="CPU+GPU+CV")
    if soc_mw is not None:
        ax.plot(ts, soc_mw / 1000.0, lw=1.0, alpha=0.8, label="SOC")
    ax.fill_between(ts, vdd_in_mw / 1000.0, alpha=0.15)
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Potencia (W)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out: Path,
                           class_names: Optional[list[str]] = None,
                           title: str = "Matriz de Confusao") -> None:
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    n = cm.shape[0]
    labels = class_names if class_names else [str(i) for i in range(n)]
    fig, ax = plt.subplots(figsize=(8, 7), dpi=120)
    if HAS_SEABORN:
        sns.heatmap(cm, annot=False, cmap="Blues", cbar=True,
                    xticklabels=labels, yticklabels=labels, ax=ax,
                    square=True, linewidths=0.3, linecolor="white")
    else:
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=90)
        ax.set_yticklabels(labels)
        fig.colorbar(im)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Verdadeiro")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray, out: Path,
                             class_names: Optional[list[str]] = None,
                             title: str = "Acuracia por classe") -> None:
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    n = cm.shape[0]
    labels = class_names if class_names else [str(i) for i in range(n)]
    fig, ax = plt.subplots(figsize=(9, 4), dpi=120)
    bars = ax.bar(range(n), per_class_acc, color="#1f77b4", edgecolor="black", alpha=0.85)
    overall = (y_true == y_pred).mean()
    ax.axhline(overall, color="#d62728", ls="--", lw=1.5, label=f"Geral={overall:.3f}")
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Acuracia")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend()
    for i, v in enumerate(per_class_acc):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
