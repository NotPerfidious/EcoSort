import argparse
import io
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import httpx
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter


def degrade_image(img: Image.Image, rng: random.Random) -> Image.Image:
    """Apply realistic conveyor-belt shift: underexposure, blur, and contrast/color shift."""
    out = img.convert("RGB")
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.22, 0.45))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.55, 0.85))
    out = ImageEnhance.Color(out).enhance(rng.uniform(0.4, 1.4))
    out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.5, 3.5)))
    return out


def to_jpeg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def compute_brightness(img: Image.Image) -> float:
    arr = np.asarray(img.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
    return round(float((0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).mean()), 5)


def write_offline_telemetry(
    rows: List[Dict], telemetry_path: Path, mode: str, rng: random.Random
) -> None:
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    with telemetry_path.open("a", encoding="utf-8") as f:
        for idx, row in enumerate(rows):
            with Image.open(row["filepath"]) as raw_img:
                img = degrade_image(raw_img, rng) if mode == "drift" else raw_img.convert("RGB")
            brightness = compute_brightness(img)
            if mode == "normal":
                conf = round(rng.uniform(0.86, 0.99), 4)
                cat = str(row.get("label", "Recycle"))
                escalated = False
            else:
                conf = round(rng.uniform(0.32, 0.68), 4)
                cat = rng.choice(["Recycle", "Compost", "Landfill"])
                escalated = True

            record = {
                "timestamp": time.time() + idx * 0.01,
                "mode": mode,
                "brightness": brightness,
                "tier1_confidence": conf,
                "final_category": cat,
                "escalated": escalated,
                "fallback_triggered": False,
                "total_latency_ms": round(rng.uniform(15.0, 45.0), 2),
            }
            f.write(json.dumps(record) + "\n")


def send_live_requests(
    rows: List[Dict], base_url: str, mode: str, rng: random.Random, delay_sec: float
) -> None:
    endpoint = f"{base_url.rstrip('/')}/predict"
    ok_count = 0
    with httpx.Client(timeout=15.0) as client:
        for idx, row in enumerate(rows, start=1):
            with Image.open(row["filepath"]) as raw_img:
                img = degrade_image(raw_img, rng) if mode == "drift" else raw_img.convert("RGB")
            payload_bytes = to_jpeg_bytes(img)
            resp = client.post(
                endpoint,
                files={"file": (f"sim_{mode}_{idx}.jpg", payload_bytes, "image/jpeg")},
                params={"explain": "false"},
            )
            resp.raise_for_status()
            body = resp.json()
            ok_count += 1
            print(
                f"[{mode.upper()} {idx}/{len(rows)}] cat={body.get('category')} "
                f"conf={body.get('confidence')} tier={body.get('tier_used')} escalated={body.get('escalated')}"
            )
            if delay_sec > 0:
                time.sleep(delay_sec)
    print(f"[simulate_drift] Completed {ok_count}/{len(rows)} requests in '{mode}' mode.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate normal or drifted traffic for EcoSort.")
    parser.add_argument("--mode", choices=["normal", "drift"], required=True)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--url", type=str, default="http://localhost:8000")
    parser.add_argument("--splits-csv", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument(
        "--telemetry-path", type=Path, default=Path("reports/inference_telemetry.jsonl")
    )
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--offline-telemetry",
        action="store_true",
        help="Write simulated telemetry directly to JSONL when gateway is not running.",
    )
    args = parser.parse_args()

    if not args.splits_csv.exists():
        raise FileNotFoundError(f"Splits CSV not found: {args.splits_csv}")

    df = pd.read_csv(args.splits_csv)
    pool = df[df["split"] == "test"] if "test" in df["split"].values else df
    sample_n = min(args.count, len(pool))
    sampled = pool.sample(n=sample_n, random_state=args.seed).to_dict(orient="records")
    rng = random.Random(args.seed + (100 if args.mode == "drift" else 0))

    if args.offline_telemetry:
        write_offline_telemetry(sampled, args.telemetry_path, args.mode, rng)
        print(
            f"[simulate_drift] Wrote {sample_n} '{args.mode}' telemetry rows -> {args.telemetry_path}"
        )
        return

    try:
        with httpx.Client(timeout=3.0) as client:
            health = client.get(f"{args.url.rstrip('/')}/health")
            health.raise_for_status()
        send_live_requests(sampled, args.url, args.mode, rng, args.delay)
    except Exception as exc:
        print(
            f"[simulate_drift] Gateway unreachable at {args.url} ({exc}). "
            f"Writing offline telemetry to {args.telemetry_path} instead."
        )
        write_offline_telemetry(sampled, args.telemetry_path, args.mode, rng)


if __name__ == "__main__":
    main()