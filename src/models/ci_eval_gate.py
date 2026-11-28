import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.utils.tracking import load_params

CLASS_NAMES = ["Recycle", "Compost", "Landfill"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class EvalImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.filepaths = df["filepath"].tolist()
        self.labels = df["label_id"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int):
        with Image.open(self.filepaths[idx]) as img:
            img = img.convert("RGB")
        return self.transform(img), self.labels[idx]


def load_benchmark_f1(
    summary_path: Path, baseline_path: Path, explicit_benchmark: float | None
) -> float:
    if explicit_benchmark is not None:
        return float(explicit_benchmark)

    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = data.get("metrics", data)
        if "test_macro_f1" in metrics:
            return float(metrics["test_macro_f1"])

    if baseline_path.exists():
        data = json.loads(baseline_path.read_text(encoding="utf-8"))
        if "test_macro_f1" in data:
            return float(data["test_macro_f1"])

    raise FileNotFoundError(
        "No benchmark Macro-F1 found in evaluation_summary.json, baseline_metrics.json, or --benchmark-f1."
    )


def evaluate_checkpoint(
    checkpoint_path: Path, splits_csv: Path, batch_size: int
) -> Dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model = timm.create_model(
        ckpt["model_name"],
        pretrained=False,
        num_classes=int(ckpt["num_classes"]),
        drop_rate=float(ckpt.get("dropout", 0.2)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    image_size = int(ckpt["image_size"])
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    splits_df = pd.read_csv(splits_csv)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    loader = DataLoader(
        EvalImageDataset(test_df, transform=eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(device))
            preds = torch.argmax(logits, dim=1)
            y_pred.extend(preds.cpu().tolist())
            y_true.extend(targets.tolist())

    return {
        "test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "test_macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "samples_evaluated": int(len(test_df)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CI/CD Model Evaluation Gate")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/processed/mobilenetv4_best.pt"),
    )
    parser.add_argument(
        "--splits-csv",
        type=Path,
        default=Path("data/processed/splits.csv"),
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=Path("reports/evaluation_summary.json"),
    )
    parser.add_argument(
        "--baseline-path",
        type=Path,
        default=Path("reports/baseline_metrics.json"),
    )
    parser.add_argument(
        "--benchmark-f1",
        type=float,
        default=None,
        help="Optional explicit benchmark Test Macro-F1 override.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="Allowed F1 drop before failing (default 0.0 = strict non-regression).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--metrics-override",
        type=Path,
        default=None,
        help="Optional JSON file containing {'test_macro_f1': ..., 'test_accuracy': ...} for fast/CI checks.",
    )
    args = parser.parse_args()

    _ = load_params("params.yaml")
    benchmark_f1 = load_benchmark_f1(args.summary_path, args.baseline_path, args.benchmark_f1)

    if args.metrics_override is not None:
        cand = json.loads(args.metrics_override.read_text(encoding="utf-8"))
        cand_f1 = float(cand["test_macro_f1"])
        cand_acc = float(cand.get("test_accuracy", cand_f1))
    else:
        if not args.checkpoint.exists():
            raise FileNotFoundError(f"Candidate checkpoint not found: {args.checkpoint}")
        if not args.splits_csv.exists():
            raise FileNotFoundError(f"Splits CSV not found: {args.splits_csv}")
        cand = evaluate_checkpoint(args.checkpoint, args.splits_csv, args.batch_size)
        cand_f1 = float(cand["test_macro_f1"])
        cand_acc = float(cand["test_accuracy"])

    passed = cand_f1 >= (benchmark_f1 - args.tolerance)
    print("| Metric | Benchmark | Candidate | Status |")
    print("| :--- | :---: | :---: | :---: |")
    print(
        f"| Test Macro-F1 | {benchmark_f1:.4f} | {cand_f1:.4f} | {'PASS' if passed else 'FAIL'} |"
    )
    print(f"| Test Accuracy | — | {cand_acc:.4f} | {'INFO' if passed else 'FAIL'} |")

    if not passed:
        raise SystemExit(
            f"[ci_eval_gate] BLOCKED: Candidate Test Macro-F1 ({cand_f1:.4f}) "
            f"is below benchmark ({benchmark_f1:.4f}, tolerance={args.tolerance:.4f})."
        )

    print("[ci_eval_gate] PASSED: Candidate meets or exceeds production benchmark.")


if __name__ == "__main__":
    main()