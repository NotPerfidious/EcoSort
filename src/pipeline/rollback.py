import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List
import shutil

import httpx
from mlflow.tracking import MlflowClient

from src.utils.tracking import load_params, setup_mlflow


def append_audit_log(audit_path: Path, event: Dict) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    existing: List[Dict] = []
    if audit_path.exists():
        try:
            existing = json.loads(audit_path.read_text(encoding="utf-8"))
            if not isinstance(existing, list):
                existing = []
        except json.JSONDecodeError:
            existing = []
    existing.append(event)
    audit_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def notify_tier1_reload(tier1_url: str) -> bool:
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.post(f"{tier1_url.rstrip('/')}/reload")
            resp.raise_for_status()
        print(f"[rollback] Notified Tier-1 reload at {tier1_url}/reload")
        return True
    except Exception as exc:
        print(f"[rollback] Tier-1 reload skipped/unreachable ({exc})")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Safely roll back @champion alias in MLflow."
    )
    parser.add_argument(
        "--version", type=str, default=None, help="Target version to restore."
    )
    parser.add_argument("--tier1-url", type=str, default="http://localhost:8001")
    parser.add_argument(
        "--audit-path", type=Path, default=Path("reports/deployment_audit.json")
    )
    args = parser.parse_args()

    params = load_params("params.yaml")
    setup_mlflow(params)

    model_name = params["mlflow"]["registered_model_name"]
    client = MlflowClient()

    try:
        cur_champ = client.get_model_version_by_alias(model_name, "champion")
        current_ver = str(cur_champ.version)
    except Exception:
        current_ver = None

    if args.version is not None:
        target_ver = str(args.version)
    else:
        prev_mv = client.get_model_version_by_alias(model_name, "previous-champion")
        target_ver = str(prev_mv.version)

    client.set_registered_model_alias(model_name, "champion", target_ver)

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": "ROLLBACK_CHAMPION",
        "model_name": model_name,
        "rolled_back_from_version": current_ver,
        "restored_champion_version": target_ver,
    }
    append_audit_log(args.audit_path, event)

    backup_dir = Path("models/backup")
    restored_files = []
    for fname in ("mobilenetv4_fp32.onnx", "mobilenetv4_int8.onnx"):
        bak = backup_dir / fname
        if bak.exists():
            shutil.copy2(bak, Path("models") / fname)
            restored_files.append(fname)
    if restored_files:
        print(f"[rollback] Restored backed-up ONNX artifacts: {restored_files}")

    notify_tier1_reload(args.tier1_url)
    print(
        f"[rollback] Restored '{model_name}' @champion -> v{target_ver} "
        f"(previous active: v{current_ver}). Audit saved to {args.audit_path}"
    )


if __name__ == "__main__":
    main()
