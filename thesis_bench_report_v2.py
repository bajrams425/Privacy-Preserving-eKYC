#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Thesis benchmark report generator (v2.1)
- Standardized CSVs in a single folder (recursively).
- Computes full stats for elapsed_time, CPU, and RAM:
  count, mean, std, min, p50 (median), p90, p95, p99, max.
- CPU is taken from 'cpu_percent' (NaNs ignored).
- RAM is taken from 'ram_mb' (NaNs ignored).
"""

import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def discover_csvs(input_root: Path):
    return sorted(input_root.rglob("*.csv"))

def read_csv_smart(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        pass
    for sep in [",", ";", "\t", "|"]:
        try:
            df = pd.read_csv(path, sep=sep, engine="python")
            if not df.empty:
                return df
        except Exception:
            continue
    try:
        return pd.read_csv(path, engine="python", encoding_errors="ignore")
    except Exception:
        return pd.DataFrame()

def to_datetime(series: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(series, errors="coerce", utc=True)
    except Exception:
        return pd.to_datetime(series, errors="coerce")

def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # derive elapsed_time if needed
    if "elapsed_time" not in df.columns and "start_time" in df.columns and "end_time" in df.columns:
        st = to_datetime(df["start_time"])
        et = to_datetime(df["end_time"])
        df["elapsed_time"] = (et - st).dt.total_seconds()
    # numeric coercions (elapsed, cpu, ram)
    for col in ["elapsed_time", "cpu_percent", "ram_mb"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def classify_from_name(path: Path):
    name = path.stem.lower()
    domain = "Liveness+Gesture" if "liveness" in name else "KYC"
    sgx = "SGX" if "sgx" in name else "No SGX"
    threading = "Multi-thread" if "multi" in name else ("Single-thread" if "single" in name else "Single-thread")
    return domain, sgx, threading

def stat_series(x: pd.Series) -> dict:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if x.empty:
        return dict(count=0, mean=np.nan, std=np.nan, min=np.nan,
                    p50=np.nan, p90=np.nan, p95=np.nan, p99=np.nan, max=np.nan)
    return {
        "count": int(x.size),
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else float("nan"),  # sample std
        "min": float(np.min(x)),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "max": float(np.max(x)),
    }

def slugify(text: str) -> str:
    return "".join(c.lower() if c.isalnum() else "-" for c in text).strip("-").replace("--", "-")

def plot_histogram(x: pd.Series, scenario: str, outdir: Path):
    x = pd.to_numeric(x, errors="coerce").dropna()
    if x.empty:
        return None
    plt.figure(figsize=(8, 5))
    bins = min(50, max(10, int(np.sqrt(len(x)))))
    plt.hist(x, bins=bins, edgecolor="black")
    mn, p95, mx = float(np.min(x)), float(np.percentile(x, 95)), float(np.max(x))
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
    for val, label in [(mn, "min"), (p95, "p95"), (mx, "max")]:
        plt.axvline(val, linestyle="--")
        ymax = plt.ylim()[1]
        plt.text(val, ymax * 0.9, label, rotation=90, va="top", ha="right")
    plt.gca().text(0.98, 0.95, f"std = {sd:.4g}", transform=plt.gca().transAxes,
                   ha="right", va="top", bbox=dict(boxstyle="round", alpha=0.2))
    plt.title(f"Elapsed Time Distribution — {scenario}")
    plt.xlabel("elapsed_time (s)")
    plt.ylabel("count")
    fname = f"{slugify(scenario)}-hist.png"
    outpath = outdir / fname
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
    return fname

def bar_with_err(labels, values, errs, title, ylabel, outname, outdir: Path):
    plt.figure(figsize=(10, 6))
    x = np.arange(len(labels))
    plt.bar(x, values, yerr=errs, capsize=5)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    path = outdir / outname
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return outname

def simple_bar(labels, values, title, ylabel, outname, outdir: Path):
    plt.figure(figsize=(10, 6))
    x = np.arange(len(labels))
    plt.bar(x, values)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    path = outdir / outname
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return outname

def build_html(title: str, discovered, summary_df, per_scenario_images, cross_imgs):
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    disp = summary_df.copy()
    table_html = disp.to_html(index=False, float_format=lambda v: f"{v:.6g}", border=0, classes="summary-table")
    discovered_html = "<br>".join(discovered) if discovered else "<i>No files found</i>"
    section_imgs_html = "".join([f'<div style="margin:12px 0;"><img src="report_images/{fn}" style="max-width:100%;"></div>' for fn in per_scenario_images])
    cross_html = "".join([f'<div style="margin:12px 0;"><img src="report_images/{fn}" style="max-width:100%;"></div>' for fn in cross_imgs])
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; }}
.summary-table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
.summary-table th, .summary-table td {{ border-bottom: 1px solid #ddd; padding: 8px; text-align: right; }}
.summary-table th:first-child, .summary-table td:first-child {{ text-align: left; }}
hr {{ border: none; border-top: 1px solid #eee; margin: 24px 0; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div>Generated: {now}</div>
<h2>Discovered Files</h2>
<p>{discovered_html}</p>
<h2>Summary Statistics</h2>
{table_html}
<hr><h2>Cross-Scenario Comparisons</h2>
{cross_html}
<hr><h2>Per-Scenario Distributions</h2>
{section_imgs_html}
</body></html>"""

def build_report(input_root: Path, out_dir: Path, title: str, filter_domain: str | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    imgdir = out_dir / "report_images"
    imgdir.mkdir(parents=True, exist_ok=True)

    files = discover_csvs(input_root)
    frames = []
    discovered = []

    for p in files:
        df = read_csv_smart(p)
        if df is None or df.empty:
            discovered.append(f"{p.name} [empty/unreadable]")
            continue
        df = normalize_df(df)
        # require elapsed_time (or derived) to exist for latency stats
        if "elapsed_time" not in df.columns:
            discovered.append(f"{p.name} [no elapsed_time and cannot derive]")
            continue

        domain, sgx, threading = classify_from_name(p)
        if filter_domain == "kyc" and domain != "KYC":
            continue
        if filter_domain == "liveness" and domain != "Liveness+Gesture":
            continue

        # ensure CPU/RAM columns exist (filled with NaNs if missing)
        if "cpu_percent" not in df.columns:
            df["cpu_percent"] = np.nan
        if "ram_mb" not in df.columns:
            df["ram_mb"] = np.nan

        df["_scenario"] = f"{domain} | {sgx} | {threading}"
        df["_domain"] = domain
        df["_sgx"] = sgx
        df["_threading"] = threading
        df["_source_file"] = p.name
        frames.append(df)
        discovered.append(p.name)

    if not frames:
        html = build_html(title, discovered, pd.DataFrame({"Note": ["No valid data found (check filter or inputs)."]}), [], [])
        with open(out_dir / "benchmark_report.html", "w", encoding="utf-8") as f:
            f.write(html)
        print(f"[WARN] No data. Report at {out_dir/'benchmark_report.html'}")
        return

    all_df = pd.concat(frames, ignore_index=True)

    # ---------- per-file summary (NOW WITH CPU/RAM FULL STATS) ----------
    per_file_rows = []
    for src, g in all_df.groupby("_source_file"):
        et_stats  = stat_series(g["elapsed_time"])
        cpu_stats = stat_series(g["cpu_percent"]) if "cpu_percent" in g.columns else stat_series(pd.Series([], dtype=float))
        ram_stats = stat_series(g["ram_mb"]) if "ram_mb" in g.columns else stat_series(pd.Series([], dtype=float))
        per_file_rows.append({
            "File": src,
            "Rows": et_stats["count"],

            "Elapsed mean": et_stats["mean"],
            "Elapsed std": et_stats["std"],
            "Elapsed min": et_stats["min"],
            "Elapsed P50": et_stats["p50"],
            "Elapsed P90": et_stats["p90"],
            "Elapsed P95": et_stats["p95"],
            "Elapsed P99": et_stats["p99"],
            "Elapsed max": et_stats["max"],

            "CPU mean": cpu_stats["mean"],
            "CPU std": cpu_stats["std"],
            "CPU min": cpu_stats["min"],
            "CPU P50": cpu_stats["p50"],
            "CPU P90": cpu_stats["p90"],
            "CPU P95": cpu_stats["p95"],
            "CPU P99": cpu_stats["p99"],
            "CPU max": cpu_stats["max"],

            "RAM mean": ram_stats["mean"],
            "RAM std": ram_stats["std"],
            "RAM min": ram_stats["min"],
            "RAM P50": ram_stats["p50"],
            "RAM P90": ram_stats["p90"],
            "RAM P95": ram_stats["p95"],
            "RAM P99": ram_stats["p99"],
            "RAM max": ram_stats["max"],
        })
    summary_by_file = pd.DataFrame(per_file_rows).sort_values("Elapsed mean", na_position="last")
    summary_by_file.to_csv(out_dir / "summary_by_file.csv", index=False)

    # ---------- per-scenario summary (NOW WITH CPU/RAM FULL STATS) ----------
    per_scenario_images = []
    rows = []
    for scenario, g in all_df.groupby("_scenario"):
        et_stats  = stat_series(g["elapsed_time"])
        cpu_stats = stat_series(g["cpu_percent"]) if "cpu_percent" in g.columns else stat_series(pd.Series([], dtype=float))
        ram_stats = stat_series(g["ram_mb"]) if "ram_mb" in g.columns else stat_series(pd.Series([], dtype=float))
        rows.append({
            "Scenario": scenario,
            "Rows": et_stats["count"],

            "Elapsed mean": et_stats["mean"],
            "Elapsed std": et_stats["std"],
            "Elapsed min": et_stats["min"],
            "Elapsed P50": et_stats["p50"],
            "Elapsed P90": et_stats["p90"],
            "Elapsed P95": et_stats["p95"],
            "Elapsed P99": et_stats["p99"],
            "Elapsed max": et_stats["max"],

            "CPU mean": cpu_stats["mean"],
            "CPU std": cpu_stats["std"],
            "CPU min": cpu_stats["min"],
            "CPU P50": cpu_stats["p50"],
            "CPU P90": cpu_stats["p90"],
            "CPU P95": cpu_stats["p95"],
            "CPU P99": cpu_stats["p99"],
            "CPU max": cpu_stats["max"],

            "RAM mean": ram_stats["mean"],
            "RAM std": ram_stats["std"],
            "RAM min": ram_stats["min"],
            "RAM P50": ram_stats["p50"],
            "RAM P90": ram_stats["p90"],
            "RAM P95": ram_stats["p95"],
            "RAM P99": ram_stats["p99"],
            "RAM max": ram_stats["max"],
        })

        # keep your elapsed_time histogram (with min/p95/max)
        imgname = plot_histogram(g["elapsed_time"], scenario, out_dir / "report_images")
        if imgname:
            per_scenario_images.append(imgname)

    summary = pd.DataFrame(rows).sort_values("Elapsed mean", na_position="last")
    summary.to_csv(out_dir / "summary.csv", index=False)

    # ---------- cross-scenario charts (unchanged visuals, but use CPU mean & RAM max) ----------
    cross_imgs = []
    labels = summary["Scenario"].tolist()

    cross_imgs.append(
        bar_with_err(
            labels,
            summary["Elapsed mean"].astype(float).values,
            summary["Elapsed std"].astype(float).values,
            "Mean Elapsed Time by Scenario",
            "Mean elapsed_time (± std)",
            "mean_elapsed_by_scenario.png",
            out_dir / "report_images",
        )
    )
    cross_imgs.append(
        simple_bar(
            labels,
            summary["Elapsed P95"].astype(float).values,
            "P95 Elapsed Time by Scenario",
            "95th percentile elapsed_time",
            "p95_elapsed_by_scenario.png",
            out_dir / "report_images",
        )
    )
    cross_imgs.append(
        simple_bar(
            labels,
            summary["CPU mean"].fillna(0).astype(float).values,
            "Average CPU by Scenario",
            "CPU mean (%)",
            "cpu_mean_by_scenario.png",
            out_dir / "report_images",
        )
    )
    cross_imgs.append(
        simple_bar(
            labels,
            summary["RAM max"].fillna(0).astype(float).values,
            "Peak RAM by Scenario",
            "RAM max (MB)",
            "ram_max_by_scenario.png",
            out_dir / "report_images",
        )
    )

    html = build_html(title, [p for p in discovered], summary, per_scenario_images, cross_imgs)
    with open(out_dir / "benchmark_report.html", "w", encoding="utf-8") as f:
        f.write(html)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input folder containing CSV files (e.g., benchmarks)")
    parser.add_argument("--out", required=True, help="Output folder")
    parser.add_argument("--title", default="Benchmarks — Evaluation Report")
    parser.add_argument("--filter-domain", choices=["kyc", "liveness"], help="Restrict to KYC or Liveness")
    parser.add_argument("--make-three", dest="make_three", action="store_true",
                        help="Generate KYC-only, Liveness-only, and Combined reports under --out")
    args = parser.parse_args()

    input_root = Path(args.input)
    out_root = Path(args.out)

    if args.make_three:
        build_report(input_root, out_root / "out_all", "KYC + Liveness — Evaluation Report")
        build_report(input_root, out_root / "out_kyc", "KYC — Evaluation Report", filter_domain="kyc")
        build_report(input_root, out_root / "out_liveness", "Liveness & Gesture — Evaluation Report", filter_domain="liveness")
    else:
        build_report(input_root, out_root, args.title, filter_domain=args.filter_domain)

if __name__ == "__main__":
    main()
