"""Coleta e parsing de metricas de sistema na Jetson via tegrastats.

tegrastats output (exemplo):
04-25-2026 21:15:59 RAM 1629/7607MB (lfb 4x4MB) SWAP 0/3804MB (cached 0MB) \
CPU [0%@729,1%@729,0%@729,0%@729,0%@729,0%@729] GR3D_FREQ 0% \
cpu@47.375C soc2@47.281C soc0@47.562C gpu@47.343C tj@48.406C soc1@48.406C \
VDD_IN 4737mW/4737mW VDD_CPU_GPU_CV 635mW/635mW VDD_SOC 1430mW/1430mW
"""
from __future__ import annotations
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


RE_RAM = re.compile(r"RAM\s+(\d+)/(\d+)MB")
RE_SWAP = re.compile(r"SWAP\s+(\d+)/(\d+)MB")
RE_CPU = re.compile(r"CPU\s+\[([^\]]+)\]")
RE_GR3D = re.compile(r"GR3D_FREQ\s+(\d+)%")
RE_TEMP = re.compile(r"(\w+)@(\d+\.\d+)C")
RE_VDD = re.compile(r"VDD_(\w+)\s+(\d+)mW/(\d+)mW")
RE_CPU_CORE = re.compile(r"(\d+)%@(\d+)")


@dataclass
class TegraSample:
    ts: float                  # epoch seconds (relative to start)
    ram_used_mb: int
    ram_total_mb: int
    swap_used_mb: int
    cpu_avg_pct: float
    cpu_per_core_pct: list[int]
    cpu_freq_mhz_avg: float
    gpu_pct: int
    temps: dict[str, float]
    vdd_in_mw: int             # consumo total INSTANT da SoC
    vdd_in_avg_mw: int         # consumo total AVG (rolling, do tegrastats)
    vdd_cpu_gpu_cv_mw: int
    vdd_soc_mw: int
    raw: str = ""


def parse_tegra_line(line: str, start_ts: float) -> Optional[TegraSample]:
    line = line.strip()
    if not line:
        return None
    m_ram = RE_RAM.search(line)
    if not m_ram:
        return None
    ram_used, ram_total = int(m_ram.group(1)), int(m_ram.group(2))

    m_swap = RE_SWAP.search(line)
    swap_used = int(m_swap.group(1)) if m_swap else 0

    m_cpu = RE_CPU.search(line)
    if m_cpu:
        cores = RE_CPU_CORE.findall(m_cpu.group(1))
        pcts = [int(p) for p, _ in cores] if cores else []
        freqs = [int(f) for _, f in cores] if cores else []
        cpu_avg = float(np.mean(pcts)) if pcts else 0.0
        cpu_freq = float(np.mean(freqs)) if freqs else 0.0
    else:
        pcts, cpu_avg, cpu_freq = [], 0.0, 0.0

    m_gpu = RE_GR3D.search(line)
    gpu = int(m_gpu.group(1)) if m_gpu else 0

    temps = {n: float(v) for n, v in RE_TEMP.findall(line)}

    vdd: dict[str, tuple[int, int]] = {}
    for n, inst, avg in RE_VDD.findall(line):
        vdd[n] = (int(inst), int(avg))

    vdd_in = vdd.get("IN", (0, 0))
    vdd_cpu_gpu = vdd.get("CPU_GPU_CV", (0, 0))
    vdd_soc = vdd.get("SOC", (0, 0))

    return TegraSample(
        ts=time.time() - start_ts,
        ram_used_mb=ram_used,
        ram_total_mb=ram_total,
        swap_used_mb=swap_used,
        cpu_avg_pct=cpu_avg,
        cpu_per_core_pct=pcts,
        cpu_freq_mhz_avg=cpu_freq,
        gpu_pct=gpu,
        temps=temps,
        vdd_in_mw=vdd_in[0],
        vdd_in_avg_mw=vdd_in[1],
        vdd_cpu_gpu_cv_mw=vdd_cpu_gpu[0],
        vdd_soc_mw=vdd_soc[0],
        raw=line,
    )


class TegraMonitor:
    """Roda tegrastats em background e coleta amostras."""

    def __init__(self, interval_ms: int = 100, log_path: Optional[Path] = None):
        self.interval_ms = interval_ms
        self.log_path = log_path or Path(f"/tmp/tegra_{os.getpid()}.log")
        self.proc: Optional[subprocess.Popen] = None
        self._fh = None
        self.start_ts: float = 0.0
        self.samples: list[TegraSample] = []

    def start(self) -> "TegraMonitor":
        # truncar log
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.log_path.open("w")
        self.proc = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=self._fh,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,  # group p/ kill limpo
        )
        self.start_ts = time.time()
        # pequeno delay p/ tegrastats comecar a escrever
        time.sleep(0.3)
        return self

    def stop(self) -> list[TegraSample]:
        if self.proc:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        if self._fh:
            self._fh.close()
            self._fh = None
        # Parse log
        lines = self.log_path.read_text(errors="replace").splitlines()
        self.samples = []
        for ln in lines:
            s = parse_tegra_line(ln, self.start_ts)
            if s is not None:
                self.samples.append(s)
        return self.samples

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ---- Aggregations ----

    def aggregate(self) -> dict:
        if not self.samples:
            return {}
        s = self.samples
        vdd = np.array([x.vdd_in_mw for x in s], dtype=np.float64)
        vdd_avg = np.array([x.vdd_in_avg_mw for x in s], dtype=np.float64)
        cpu = np.array([x.cpu_avg_pct for x in s])
        gpu = np.array([x.gpu_pct for x in s])
        ram = np.array([x.ram_used_mb for x in s])

        all_temps: dict[str, list[float]] = {}
        for x in s:
            for k, v in x.temps.items():
                all_temps.setdefault(k, []).append(v)
        temp_max = {k: float(max(v)) for k, v in all_temps.items()}
        temp_avg = {k: float(np.mean(v)) for k, v in all_temps.items()}

        return {
            "n_samples": len(s),
            "duration_s": s[-1].ts - s[0].ts,
            "power_mw_mean": float(vdd.mean()),
            "power_mw_peak": float(vdd.max()),
            "power_mw_min": float(vdd.min()),
            "power_mw_p95": float(np.percentile(vdd, 95)),
            "power_mw_avg_reported": float(vdd_avg.mean()),
            "cpu_pct_mean": float(cpu.mean()),
            "cpu_pct_peak": float(cpu.max()),
            "gpu_pct_mean": float(gpu.mean()),
            "gpu_pct_peak": float(gpu.max()),
            "ram_mb_mean": float(ram.mean()),
            "ram_mb_peak": float(ram.max()),
            "ram_mb_total": s[0].ram_total_mb,
            "temp_max_C": temp_max,
            "temp_avg_C": temp_avg,
        }

    def to_arrays(self) -> dict[str, np.ndarray]:
        if not self.samples:
            return {}
        s = self.samples
        return {
            "ts": np.array([x.ts for x in s]),
            "vdd_in_mw": np.array([x.vdd_in_mw for x in s]),
            "vdd_cpu_gpu_cv_mw": np.array([x.vdd_cpu_gpu_cv_mw for x in s]),
            "vdd_soc_mw": np.array([x.vdd_soc_mw for x in s]),
            "cpu_pct": np.array([x.cpu_avg_pct for x in s]),
            "gpu_pct": np.array([x.gpu_pct for x in s]),
            "ram_mb": np.array([x.ram_used_mb for x in s]),
            "temp_cpu_C": np.array([x.temps.get("cpu", float("nan")) for x in s]),
            "temp_gpu_C": np.array([x.temps.get("gpu", float("nan")) for x in s]),
            "temp_tj_C": np.array([x.temps.get("tj", float("nan")) for x in s]),
        }


def latency_stats(latencies_ms: np.ndarray) -> dict:
    """Estatisticas robustas de latencia."""
    a = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean_ms": float(a.mean()),
        "std_ms": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min_ms": float(a.min()),
        "max_ms": float(a.max()),
        "p50_ms": float(np.percentile(a, 50)),
        "p90_ms": float(np.percentile(a, 90)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "p999_ms": float(np.percentile(a, 99.9)),
        "jitter_p99_p50_ms": float(np.percentile(a, 99) - np.percentile(a, 50)),
        "fps": float(1000.0 / a.mean()) if a.mean() > 0 else 0.0,
    }
