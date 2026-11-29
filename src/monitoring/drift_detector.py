import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def ks_2sample_stat_and_pvalue(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Two-sample Kolmogorov-Smirnov statistic and asymptotic p-value without external SciPy dependency."""
    a_sorted = np.sort(np.asarray(a, dtype=np.float64))
    b_sorted = np.sort(np.asarray(b, dtype=np.float64))
    n1, n2 = len(a_sorted), len(b_sorted)
    if n1 == 0 or n2 == 0:
        return {"ks_stat": 0.0, "p_value": 1.0}

    combined = np.sort(np.concatenate([a_sorted, b_sorted]))
    cdf1 = np.searchsorted(a_sorted, combined, side="right") / n1
    cdf2 = np.searchsorted(b_sorted, combined, side="right") / n2
    d_stat = float(np.max(np.abs(cdf1 - cdf2)))

    en = math.sqrt((n1 * n2) / float(n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * d_stat
    # Kolmogorov survival approximation
    terms = [
        2.0 * ((-1.0) ** (k - 1)) * math.exp(-2.0 * (lam**2) * (k**2))
        for k in range(1, 6)
    ]
    p_val = max(0.0, min(1.0, sum(terms)))
    return {"ks_stat": round(d_stat, 4), "p_value": round(p_val, 4)}


def compute_psi(
    expected_probs: Dict[str, float], actual_probs: Dict[str, float]
) -> float:
    """Population Stability Index (PSI) across class distributions."""
    eps = 1e-6
    psi = 0.0
    for cls, exp_p in expected_probs.items():
        act_p = actual_probs.get(cls, 0.0)
        p_exp = max(float(exp_p), eps)
        p_act = max(float(act_p), eps)
        psi += (p_act - p_exp) * math.log(p_act / p_exp)
    return round(float(psi), 4)


def load_telemetry(telemetry_path: Path, window_size: int) -> List[Dict[str, Any]]:
    if not telemetry_path.exists():
        return []
    lines = telemetry_path.read_text(encoding="utf-8").splitlines()
    recent = lines[-window_size:] if window_size > 0 else lines
    records: List[Dict[str, Any]] = []
    for line in recent:
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def write_html_report(report: Dict[str, Any], html_path: Path) -> None:
    html_path.parent.mkdir(parents=True, exist_ok=True)
    status_color = "#dc2626" if report["drift_detected"] else "#16a34a"
    status_text = "DRIFT DETECTED" if report["drift_detected"] else "HEALTHY (NO DRIFT)"
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>EcoSort Drift Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #1f2937; }}
    .badge {{ display: inline-block; padding: 6px 12px; border-radius: 6px; color: #fff; background: {status_color}; font-weight: bold; }}
    pre {{ background: #f3f4f6; padding: 16px; border-radius: 8px; overflow-x: auto; }}
  </style>
</head>
<body>
  <h1>EcoSort — Drift Detection Report</h1>
  <p><span class="badge">{status_text}</span></p>
  <p><strong>Window Samples Evaluated:</strong> {report["window_samples"]} | <strong>Reasons:</strong> {", ".join(report["drift_reasons"]) or "None"}</p>
  <h2>Report JSON</h2>
  <pre>{json.dumps(report, indent=2)}</pre>
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect input and prediction drift for EcoSort."
    )
    parser.add_argument(
        "--reference-stats", type=Path, default=Path("models/reference_stats.json")
    )
    parser.add_argument(
        "--telemetry-path", type=Path, default=Path("reports/inference_telemetry.jsonl")
    )
    parser.add_argument("--window-size", type=int, default=40)
    parser.add_argument("--ks-p-threshold", type=float, default=0.05)
    parser.add_argument("--psi-threshold", type=float, default=0.20)
    parser.add_argument("--min-confidence", type=float, default=0.75)
    parser.add_argument(
        "--json-out", type=Path, default=Path("reports/drift_report.json")
    )
    parser.add_argument(
        "--html-out", type=Path, default=Path("reports/drift_report.html")
    )
    parser.add_argument("--auto-retrain", action="store_true")
    parser.add_argument("--tier1-url", type=str, default="http://localhost:8001")

    args = parser.parse_args()

    if not args.reference_stats.exists():
        raise FileNotFoundError(f"Reference stats not found: {args.reference_stats}")

    ref = json.loads(args.reference_stats.read_text(encoding="utf-8"))
    ref_brightness = np.array(
        ref.get("input_stats", {}).get("brightness_samples", []), dtype=np.float64
    )
    ref_conf = np.array(
        ref.get("prediction_stats", {}).get("confidence_samples", []), dtype=np.float64
    )
    ref_priors = ref.get("prediction_stats", {}).get(
        "class_priors", {"Recycle": 0.33, "Compost": 0.34, "Landfill": 0.33}
    )

    records = load_telemetry(args.telemetry_path, args.window_size)
    cur_brightness = np.array(
        [
            float(r["brightness"])
            for r in records
            if "brightness" in r and r["brightness"] is not None
        ],
        dtype=np.float64,
    )
    cur_conf = np.array(
        [
            float(r["tier1_confidence"])
            for r in records
            if "tier1_confidence" in r and r["tier1_confidence"] is not None
        ],
        dtype=np.float64,
    )

    cats = [r.get("final_category") for r in records if r.get("final_category")]
    total_cats = max(len(cats), 1)
    cur_priors = {
        cls: round(sum(1 for c in cats if c == cls) / total_cats, 4)
        for cls in ref_priors
    }

    brightness_ks = ks_2sample_stat_and_pvalue(ref_brightness, cur_brightness)
    conf_ks = ks_2sample_stat_and_pvalue(ref_conf, cur_conf)
    psi_score = compute_psi(ref_priors, cur_priors)
    mean_conf = (
        float(np.mean(cur_conf))
        if len(cur_conf) > 0
        else float(ref.get("prediction_stats", {}).get("confidence_mean", 1.0))
    )

    reasons: List[str] = []
    if len(cur_brightness) > 0 and brightness_ks["p_value"] < args.ks_p_threshold:
        reasons.append(f"input_brightness_ks_drift (p={brightness_ks['p_value']})")
    if len(cur_conf) > 0 and conf_ks["p_value"] < args.ks_p_threshold:
        reasons.append(f"prediction_confidence_ks_drift (p={conf_ks['p_value']})")
    if len(cats) > 0 and psi_score >= args.psi_threshold:
        reasons.append(f"class_distribution_psi_drift (psi={psi_score})")
    if mean_conf < args.min_confidence:
        reasons.append(
            f"mean_confidence_below_threshold ({mean_conf:.4f} < {args.min_confidence})"
        )

    report = {
        "drift_detected": len(reasons) > 0,
        "drift_reasons": reasons,
        "window_samples": len(records),
        "input_brightness": {
            "ref_mean": ref.get("input_stats", {}).get("brightness_mean"),
            "cur_mean": (
                round(float(np.mean(cur_brightness)), 5)
                if len(cur_brightness) > 0
                else None
            ),
            **brightness_ks,
        },
        "prediction_confidence": {
            "ref_mean": ref.get("prediction_stats", {}).get("confidence_mean"),
            "cur_mean": round(mean_conf, 5),
            **conf_ks,
        },
        "class_distribution": {
            "ref_priors": ref_priors,
            "cur_priors": cur_priors,
            "psi": psi_score,
            "psi_threshold": args.psi_threshold,
        },
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_html_report(report, args.html_out)

    print(
        f"[drift_detector] drift_detected={report['drift_detected']} | "
        f"samples={len(records)} | reasons={reasons}"
    )

    if report["drift_detected"] and args.auto_retrain:
        print(
            "[drift_detector] Auto-retrain triggered -> running src.pipeline.retrain_and_promote"
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.pipeline.retrain_and_promote",
                "--export-onnx",
                "--tier1-url",
                args.tier1_url,
            ],
            check=False,
        )


if __name__ == "__main__":
    main()
