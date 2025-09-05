#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Thesis benchmark report generator (v2) for standardized CSVs in a single folder.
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
    if "elapsed_time" not in df.columns and "start_time" in df.columns and "end_time" in df.columns:
        st = to_datetime(df["start_time"])
        et = to_datetime(df["end_time"])
        df["elapsed_time"] = (et - st).dt.total_seconds()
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
        return dict(count=0, mean=np.nan, std=np.nan, min=np.nan, p50=np.nan, p90=np.nan, p95=np.nan, p99=np.nan, max=np.nan)
    return {
        "count": int(x.size),
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else float("nan"),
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
    plt.gca().text(0.98, 0.95, f"std = {sd:.4g}", transform=plt.gca().transAxes, ha="right", va="top", bbox=dict(boxstyle="round", alpha=0.2))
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
        if "elapsed_time" not in df.columns:
            discovered.append(f"{p.name} [no elapsed_time and cannot derive]")
            continue

        domain, sgx, threading = classify_from_name(p)
        if filter_domain == "kyc" and domain != "KYC":
            continue
        if filter_domain == "liveness" and domain != "Liveness+Gesture":
            continue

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

    # per-file summary
    per_file_rows = []
    for src, g in all_df.groupby("_source_file"):
        st = stat_series(g["elapsed_time"])
        cpu_avg = float(pd.to_numeric(g["cpu_percent"], errors="coerce").dropna().mean()) if "cpu_percent" in g.columns else np.nan
        ram_peak = float(pd.to_numeric(g["ram_mb"], errors="coerce").dropna().max()) if "ram_mb" in g.columns else np.nan
        per_file_rows.append({
            "File": src,
            "Rows": st["count"],
            "Mean elapsed": st["mean"],
            "Std dev": st["std"],
            "Min": st["min"],
            "P50": st["p50"],
            "P90": st["p90"],
            "P95": st["p95"],
            "P99": st["p99"],
            "Max": st["max"],
            "CPU avg (cpu_percent)": cpu_avg,
            "RAM peak (ram_mb)": ram_peak,
        })
    summary_by_file = pd.DataFrame(per_file_rows).sort_values("Mean elapsed", na_position="last")
    summary_by_file.to_csv(out_dir / "summary_by_file.csv", index=False)

    # per-scenario summary + images
    per_scenario_images = []
    rows = []
    for scenario, g in all_df.groupby("_scenario"):
        st = stat_series(g["elapsed_time"])
        cpu_avg = float(pd.to_numeric(g["cpu_percent"], errors="coerce").dropna().mean()) if "cpu_percent" in g.columns else np.nan
        ram_peak = float(pd.to_numeric(g["ram_mb"], errors="coerce").dropna().max()) if "ram_mb" in g.columns else np.nan
        rows.append({
            "Scenario": scenario,
            "Rows": st["count"],
            "Mean elapsed": st["mean"],
            "Std dev": st["std"],
            "Min": st["min"],
            "P50": st["p50"],
            "P90": st["p90"],
            "P95": st["p95"],
            "P99": st["p99"],
            "Max": st["max"],
            "CPU avg (cpu_percent)": cpu_avg,
            "RAM peak (ram_mb)": ram_peak,
        })
        imgname = plot_histogram(g["elapsed_time"], scenario, imgdir)
        if imgname:
            per_scenario_images.append(imgname)

    summary = pd.DataFrame(rows).sort_values("Mean elapsed", na_position="last")
    summary.to_csv(out_dir / "summary.csv", index=False)

    # cross-scenario charts
    cross_imgs = []
    labels = summary["Scenario"].tolist()
    means = summary["Mean elapsed"].astype(float).values
    stds  = summary["Std dev"].astype(float).values
    p95s  = summary["P95"].astype(float).values
    cross_imgs.append(bar_with_err(labels, means, stds,
        "Mean Elapsed Time by Scenario", "Mean elapsed_time (± std)",
        "mean_elapsed_by_scenario.png", imgdir))
    cross_imgs.append(simple_bar(labels, p95s,
        "P95 Elapsed Time by Scenario", "95th percentile elapsed_time",
        "p95_elapsed_by_scenario.png", imgdir))
    cross_imgs.append(simple_bar(labels,
        summary["CPU avg (cpu_percent)"].fillna(0).astype(float).values,
        "Average CPU by Scenario", "CPU avg (cpu_percent)",
        "cpu_avg_by_scenario.png", imgdir))
    cross_imgs.append(simple_bar(labels,
        summary["RAM peak (ram_mb)"].fillna(0).astype(float).values,
        "Peak RAM by Scenario", "RAM peak (ram_mb)",
        "ram_peak_by_scenario.png", imgdir))

    html = build_html(title, [p for p in discovered], summary, per_scenario_images, cross_imgs)
    with open(out_dir / "benchmark_report.html", "w", encoding="utf-8") as f:
        f.write(html)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input folder containing CSV files (e.g., benchmarks)")
    parser.add_argument("--out", required=True, help="Output folder")
    parser.add_argument("--title", default="Benchmarks — Evaluation Report")
    parser.add_argument("--filter-domain", choices=["kyc", "liveness"], help="Restrict to KYC or Liveness")
    parser.add_argument("--make-three", dest="make_three", action="store_true", help="Generate KYC-only, Liveness-only, and Combined reports under --out")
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
