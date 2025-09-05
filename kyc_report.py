#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KYC-only benchmark report (handles mixed schemas + blanks robustly).

Key features
- KYC ONLY (skips any file whose path/name mentions liveness/gesture)
- Recursively scans input folder(s) for CSV and csv-like files (even extension-less or ...multicsv)
- Classifies scenarios by SGX vs No SGX, and Single vs Multi (worker_id present or A/B/C suffix or *multi* in path)
- Normalizes schema:
  • derives elapsed_time from end_time - start_time when needed
  • coerces booleans for success/passed/status
  • UNIFIED metrics: always outputs "CPU avg" + source column, and "RAM peak" + source column
- Stats per scenario & per file: count, mean, std, min, p50, p90, p95, p99, max
- Plots:
  • Per-scenario histograms (min/p95/max lines + std dev box)
  • Cross-scenario bars: mean±std, p95, CPU avg, RAM peak
- Outputs HTML report + PNG images + summaries CSVs
"""

import argparse
import csv
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Discovery ----------

DELIMS = [",", ";", "\t", "|"]

def is_csv_like(path: Path, sniff_bytes: int = 4096) -> bool:
    """Detect if a file is CSV-like using a quick content sniff (handles extension-less/typo names)."""
    try:
        with open(path, "rb") as f:
            chunk = f.read(sniff_bytes)
        if not chunk:
            return False
        text = None
        for enc in ("utf-8", "latin-1"):
            try:
                text = chunk.decode(enc)
                break
            except Exception:
                continue
        if text is None:
            return False
        if "\n" not in text and "\r" not in text:
            return False
        return any(text.count(d) >= 3 for d in DELIMS)
    except Exception:
        return False

def discover_files(inputs):
    """Return KYC-only CSV-like files under input paths (excludes liveness/gesture by name/path)."""
    files = []
    for inp in inputs:
        root = Path(inp)
        candidates = []
        if root.is_file():
            candidates = [root]
        else:
            # include *.csv, *csv (typo), and everything (then filter with is_csv_like)
            patterns = ["**/*.csv", "**/*csv", "**/*"]
            seen = set()
            for pat in patterns:
                for p in root.glob(pat):
                    if p.is_file() and p not in seen:
                        seen.add(p)
                        candidates.append(p)
        # filter to CSV-like + exclude liveness/gesture
        for p in candidates:
            low_parts = [s.lower() for s in p.parts]
            low_name = p.name.lower()
            if any(("liveness" in s or "gesture" in s) for s in low_parts) or \
               ("liveness" in low_name or "gesture" in low_name):
                continue
            if low_name.endswith(".csv") or low_name.endswith("csv") or is_csv_like(p):
                files.append(p)
    return sorted(set(files))

# ---------- IO / Normalization ----------

def read_csv_smart(path: Path) -> pd.DataFrame:
    """Read CSV with flexible delimiter/encoding detection; blank cells -> NaN."""
    # Try sniffing first line for delimiter
    try:
        with open(path, "rb") as fb:
            raw = fb.read(8192)
        for enc in ("utf-8", "latin-1"):
            try:
                text = raw.decode(enc, errors="ignore")
                first_line = text.splitlines()[0] if text else ""
                if first_line:
                    dialect = csv.Sniffer().sniff(first_line)
                    sep = dialect.delimiter
                else:
                    sep = ","
                df = pd.read_csv(path, sep=sep, encoding=enc, engine="python")
                if not df.empty:
                    return df
            except Exception:
                continue
    except Exception:
        pass

    # Fallback attempts
    for sep, engine in [(None, "python"), (",", "c"), ("\t", "python"), (";", "python"), ("|", "python")]:
        for enc in ("utf-8", "latin-1"):
            try:
                df = pd.read_csv(path, sep=sep, engine=engine, encoding=enc)
                if isinstance(df.columns, pd.RangeIndex):
                    df = pd.read_csv(path, sep=sep, engine=engine, encoding=enc, header=0)
                return df
            except Exception:
                continue

    # Last resort
    try:
        return pd.read_csv(path, engine="python", encoding_errors="ignore")
    except Exception:
        return pd.DataFrame()

def to_datetime(series: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(series, errors="coerce", utc=True)
    except Exception:
        return pd.to_datetime(series, errors="coerce")

def coerce_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    s = series.astype(str).str.strip().str.lower()
    mapping = {
        "true": True, "false": False,
        "1": True, "0": False,
        "yes": True, "no": False,
        "pass": True, "passed": True, "ok": True, "success": True,
        "fail": False, "failed": False, "error": False, "false": False,
    }
    return s.map(mapping).astype("boolean")

def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # elapsed_time
    if "elapsed_time" not in df.columns:
        if "start_time" in df.columns and "end_time" in df.columns:
            st = to_datetime(df["start_time"])
            et = to_datetime(df["end_time"])
            df["elapsed_time"] = (et - st).dt.total_seconds()

    # booleans
    for col in ["success", "passed", "gesture_passed", "liveness_passed"]:
        if col in df.columns:
            df[col] = coerce_bool(df[col])
    if "status" in df.columns:
        df["status"] = coerce_bool(df["status"])

    # generic success flag
    if "success" in df.columns:
        df["_is_success"] = df["success"]
    elif "passed" in df.columns:
        df["_is_success"] = df["passed"]
    elif "status" in df.columns:
        df["_is_success"] = df["status"]
    else:
        df["_is_success"] = pd.Series([pd.NA] * len(df), dtype="boolean")

    # numeric coercions
    for col in ["elapsed_time", "cpu_percent", "cpu_percent_avg", "ram_mb", "ram_mb_peak"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ensure worker_id column exists (to avoid KeyError later)
    if "worker_id" not in df.columns:
        df["worker_id"] = pd.NA

    return df

# ---------- Classification (KYC only) ----------

def classify_sgx(df: pd.DataFrame, path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    if any("sgx" in s for s in parts):
        return "SGX"
    if any(c in df.columns for c in ["zkp", "cpu_percent_avg", "ram_mb_peak", "face_used"]):
        return "SGX"
    return "No SGX"

def file_suffix_worker_id(path: Path) -> str | None:
    stem = path.stem
    if len(stem) >= 1 and stem[-1] in ("A","B","C","a","b","c"):
        return stem[-1].upper()
    return None

def classify_threading(df: pd.DataFrame, path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    name = path.name.lower()
    if "worker_id" in df.columns and df["worker_id"].notna().any():
        return "Multi-thread"
    if "multi" in name or any("multi" in s for s in parts):
        return "Multi-thread"
    if "single" in name or any("single" in s for s in parts):
        return "Single-thread"
    if file_suffix_worker_id(path) is not None:
        return "Multi-thread"
    return "Single-thread"

# ---------- Metrics helpers (UNIFIED COLUMNS) ----------

def get_cpu_value_and_source(df: pd.DataFrame) -> tuple[float, str | None]:
    """Return a unified CPU avg value and the source column name used."""
    # prefer averaged metric if present, else percent
    for c in ["cpu_percent_avg", "cpu_percent"]:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce").dropna()
            if not s.empty:
                return float(s.mean()), c
    return float("nan"), None

def get_ram_peak_and_source(df: pd.DataFrame) -> tuple[float, str | None]:
    """Return a unified RAM peak and the source column name used."""
    # prefer peak metric if present, else ram_mb (take max across rows)
    for c in ["ram_mb_peak", "ram_mb"]:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce").dropna()
            if not s.empty:
                return float(s.max()), c
    return float("nan"), None

def stat_series(x: pd.Series) -> dict:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if x.empty:
        return dict(count=0, mean=np.nan, std=np.nan, min=np.nan, p50=np.nan, p90=np.nan, p95=np.nan, p99=np.nan, max=np.nan)
    return {
        "count": int(x.size),
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else np.nan,
        "min": float(np.min(x)),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "max": float(np.max(x)),
    }

# ---------- Plotting ----------

def slugify(text: str) -> str:
    return "".join(c.lower() if c.isalnum() else "-" for c in text).strip("-").replace("--", "-")

def plot_histogram(x: pd.Series, scenario: str, outdir: Path) -> str | None:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if x.empty:
        return None
    plt.figure(figsize=(8,5))
    bins = min(50, max(10, int(np.sqrt(len(x)))))
    plt.hist(x, bins=bins)  # (no explicit colors per guidance)
    mn, p95, mx = float(np.min(x)), float(np.percentile(x, 95)), float(np.max(x))
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
    for val, label in [(mn, "min"), (p95, "p95"), (mx, "max")]:
        plt.axvline(val, linestyle="--")
        ymax = plt.ylim()[1]
        plt.text(val, ymax*0.9, label, rotation=90, va="top", ha="right")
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

def bar_with_err(labels, values, errs, title, ylabel, outname, outdir: Path) -> str:
    plt.figure(figsize=(10,6))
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

def simple_bar(labels, values, title, ylabel, outname, outdir: Path) -> str:
    plt.figure(figsize=(10,6))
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

# ---------- HTML ----------

def build_html(title: str, discovered: list[str], summary_df: pd.DataFrame,
               per_scenario_images: list[str], cross_imgs: list[str]) -> str:
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    disp = summary_df.copy()
    for col in ["Success rate"]:
        if col in disp.columns:
            disp[col] = disp[col].apply(lambda v: "" if pd.isna(v) else f"{100*float(v):.2f}%")
    table_html = disp.to_html(index=False, float_format=lambda v: f"{v:.6g}", border=0, classes="summary-table")
    discovered_html = "<br>".join(discovered) if discovered else "<i>No KYC files found</i>"
    section_imgs_html = "".join([f'<div style="margin:12px 0;"><img src="report_images/{fn}" style="max-width:100%;"></div>'
                                 for fn in per_scenario_images])
    cross_html = "".join([f'<div style="margin:12px 0;"><img src="report_images/{fn}" style="max-width:100%;"></div>'
                          for fn in cross_imgs])
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; }}
h1, h2, h3 {{ margin: 0.4em 0; }}
.summary-table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
.summary-table th, .summary-table td {{ border-bottom: 1px solid #ddd; padding: 8px; text-align: right; }}
.summary-table th:first-child, .summary-table td:first-child {{ text-align: left; }}
.small {{ color: #666; font-size: 12px; }}
.code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background:#f7f7f7; padding:2px 6px; border-radius:4px; }}
hr {{ border: none; border-top: 1px solid #eee; margin: 24px 0; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="small">Generated: {now}</div>

<h2>Discovered KYC Files</h2>
<p>{discovered_html}</p>

<h2>Summary Statistics</h2>
{table_html}

<hr>
<h2>Cross-Scenario Comparisons</h2>
{cross_html}

<hr>
<h2>Per-Scenario Distributions</h2>
{section_imgs_html}

<hr>
<h2>Notes</h2>
<ul>
<li>Stats computed on <span class="code">elapsed_time</span>. If missing, derived from <span class="code">end_time - start_time</span>.</li>
<li>Histograms mark <b>min</b>, <b>p95</b>, <b>max</b>, with a textbox showing <b>std dev</b>.</li>
<li><b>CPU avg</b> uses either <span class="code">cpu_percent_avg</span> or <span class="code">cpu_percent</span> (shown in "CPU metric source").</li>
<li><b>RAM peak</b> uses either <span class="code">ram_mb_peak</span> or <span class="code">ram_mb</span> maximum (shown in "RAM metric source").</li>
</ul>
</body>
</html>"""

# ---------- Build Report (KYC only) ----------

def classify_and_normalize(path: Path, df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_df(df)
    # SGX + threading classification
    parts = [p.lower() for p in path.parts]
    if any("sgx" in s for s in parts) or any(c in df.columns for c in ["zkp","cpu_percent_avg","ram_mb_peak","face_used"]):
        sgx = "SGX"
    else:
        sgx = "No SGX"
    name = path.name.lower()
    if ("worker_id" in df.columns and df["worker_id"].notna().any()) or "multi" in name or any("multi" in s for s in parts):
        threading = "Multi-thread"
    elif "single" in name or any("single" in s for s in parts):
        threading = "Single-thread"
    else:
        stem = path.stem
        threading = "Multi-thread" if len(stem) >= 1 and stem[-1] in ("A","B","C","a","b","c") else "Single-thread"

    # Fill worker_id from suffix if missing
    if df["worker_id"].isna().all():
        suf = file_suffix_worker_id(path)
        if suf:
            df["worker_id"] = suf

    df["_scenario"] = f"KYC | {sgx} | {threading}"
    df["_sgx"] = sgx
    df["_threading"] = threading
    df["_source_file"] = path.name
    return df

def build_report(input_paths, out_dir, title):
    outdir = Path(out_dir)
    imgdir = outdir / "report_images"
    outdir.mkdir(parents=True, exist_ok=True)
    imgdir.mkdir(parents=True, exist_ok=True)

    files = discover_files(input_paths)
    frames, discovered = [], []
    for p in files:
        df = read_csv_smart(p)
        if df is None or df.empty:
            discovered.append(f"{p.name} [empty/unreadable]")
            continue
        df = classify_and_normalize(p, df)
        frames.append(df)
        discovered.append(p.name)

    if not frames:
        html = build_html(title, discovered, pd.DataFrame({"Note": ["No valid KYC data found"]}), [], [])
        with open(outdir / "benchmark_report.html", "w", encoding="utf-8") as f:
            f.write(html)
        print(f"[WARN] No KYC data. Report at {outdir/'benchmark_report.html'}")
        return

    all_df = pd.concat(frames, ignore_index=True)

    # ---- per-file summary ----
    per_file_rows = []
    for src, g in all_df.groupby("_source_file"):
        st = stat_series(g["elapsed_time"]) if "elapsed_time" in g.columns else stat_series(pd.Series([], dtype=float))
        cpu_avg, cpu_src = get_cpu_value_and_source(g)
        ram_peak, ram_src = get_ram_peak_and_source(g)
        sr = float(g["_is_success"].astype("float").mean()) if "_is_success" in g.columns and g["_is_success"].notna().any() else np.nan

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
            "Success rate": sr,
            "CPU avg": cpu_avg,
            "CPU metric source": cpu_src or "",
            "RAM peak": ram_peak,
            "RAM metric source": ram_src or "",
        })
    summary_by_file = pd.DataFrame(per_file_rows).sort_values("Mean elapsed", na_position="last")
    summary_by_file.to_csv(outdir / "summary_by_file.csv", index=False)

    # ---- per-scenario summary + hist ----
    rows, per_scenario_images = [], []
    for scenario, g in all_df.groupby("_scenario"):
        st = stat_series(g["elapsed_time"])
        cpu_avg, cpu_src = get_cpu_value_and_source(g)
        ram_peak, ram_src = get_ram_peak_and_source(g)
        sr = float(g["_is_success"].astype("float").mean()) if g["_is_success"].notna().any() else np.nan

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
            "Success rate": sr,
            "CPU avg": cpu_avg,
            "CPU metric source": cpu_src or "",
            "RAM peak": ram_peak,
            "RAM metric source": ram_src or "",
        })

        imgname = plot_histogram(g["elapsed_time"], scenario, imgdir)
        if imgname:
            per_scenario_images.append(imgname)

    summary = pd.DataFrame(rows).sort_values("Mean elapsed", na_position="last")
    summary.to_csv(outdir / "summary.csv", index=False)

    # ---- cross-scenario charts (use unified cols) ----
    cross_imgs = []
    if not summary.empty and summary["Mean elapsed"].notna().any():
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

        if "CPU avg" in summary.columns and summary["CPU avg"].notna().any():
            cross_imgs.append(simple_bar(labels,
                summary["CPU avg"].fillna(0).astype(float).values,
                "Average CPU by Scenario", "CPU avg",
                "cpu_avg_by_scenario.png", imgdir))

        if "RAM peak" in summary.columns and summary["RAM peak"].notna().any():
            cross_imgs.append(simple_bar(labels,
                summary["RAM peak"].fillna(0).astype(float).values,
                "Peak RAM by Scenario", "RAM peak (MB)",
                "ram_peak_by_scenario.png", imgdir))

    # ---- HTML ----
    html = build_html(title, [p.name for p in files], summary, per_scenario_images, cross_imgs)
    with open(outdir / "benchmark_report.html", "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[OK] Report: {outdir/'benchmark_report.html'}")
    print(f"[OK] Images: {imgdir}")
    print(f"[OK] Summary (scenario): {outdir/'summary.csv'}")
    print(f"[OK] Summary (file): {outdir/'summary_by_file.csv'}")

# ---------- CLI ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True, help="KYC folder(s) or files")
    ap.add_argument("--out", required=True, help="Output folder")
    ap.add_argument("--title", default="KYC Benchmarks — Evaluation Report")
    args = ap.parse_args()
    build_report(args.input, args.out, args.title)

if __name__ == "__main__":
    main()
