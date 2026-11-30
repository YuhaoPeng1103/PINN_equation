"""Temple 界相对 Weinstein 界的收紧倍数（论文 §6.9 用）。

Weinstein 区间的宽度是 2ρ（Lemma 1），Temple 区间的宽度是
ρ²/(b−η) + ρ²/(η−a) ≈ ρ²/γ，因此

    gain = Weinstein width / Temple width ≈ 2γ/ρ

也就是"用谱隙换精度"的倍数：残差越小、谱隙越大，二次界越划算。这个数
是回答"既然 Lehmann–Goerisch 更紧，为什么这里用 Temple"的定量依据——
Temple 只需要 ρ 和 γ 两个量，代价已经在证书里付过了。

读 ``runs/certificates_filtered/*.json``（滤波后的证书），写
``runs/certificates/temple_gain.json``。

用法：
    python scripts/temple_gain.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRCS = (ROOT / "runs/certificates_filtered", ROOT / "runs/certificates_filtered2d")
OUT = ROOT / "runs/certificates/temple_gain.json"

POTENTIALS = (
    "harmonic2d",
    "well2d",
    "anharmonic2d",
    "harmonic",
    "infinite_well",
    "finite_well",
)


def _potential(path: str) -> str:
    name = Path(path).name
    for p in POTENTIALS:  # longest names first, so harmonic2d beats harmonic
        if p in name:
            return p
    return "unknown"


def main() -> int:
    rows = []
    files = [src / "summary.json" for src in SRCS]
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("runs") or data.get("entries") or []
        for run in data:
            if "\\certs\\" in str(run.get("path", "")):
                continue  # the learnable-energy group, not the main sweep
            cert = run.get("filtered_certificate") or {}
            if not cert.get("valid"):
                continue
            rho = float(cert["residual_norm"])
            gap = float(cert["spectral_gap"])
            width_t = float(run["filtered_width"])
            width_w = 2.0 * rho
            if width_t <= 0 or rho <= 0:
                continue
            rows.append(
                {
                    "run": Path(run["filtered_path"]).name,
                    "potential": run.get("potential") or _potential(run["filtered_path"]),
                    "residual": rho,
                    "gap": gap,
                    "temple_width": width_t,
                    "weinstein_width": width_w,
                    "gain": width_w / width_t,
                }
            )
    by_pot = {}
    for row in rows:
        by_pot.setdefault(row["potential"], []).append(row["gain"])
    summary = {
        "n_runs": len(rows),
        "gain_median": sorted(r["gain"] for r in rows)[len(rows) // 2],
        "gain_range": [
            min(r["gain"] for r in rows),
            max(r["gain"] for r in rows),
        ],
        "by_potential": {
            k: {"n": len(v), "median": sorted(v)[len(v) // 2], "min": min(v), "max": max(v)}
            for k, v in sorted(by_pot.items())
        },
        "runs": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{len(rows)} runs; median gain {summary['gain_median']:.1f} "
          f"(range {summary['gain_range'][0]:.1f}--{summary['gain_range'][1]:.1f})")
    for k, v in summary["by_potential"].items():
        print(f"  {k:14s} n={v['n']:2d} median {v['median']:9.1f} "
              f"({v['min']:.1f}--{v['max']:.1f})")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
