import json
import numpy as np
from typing import Dict, Any


def pretty_print_analysis(result: Dict[str, Any]):
    """
    Console-friendly summary of lung sound analysis.
    """
    print("=" * 60)
    print("LUNG SOUND ANALYSIS SUMMARY")
    print("=" * 60)

    if "prediction" in result:
        print(f"Predicted Disease : {result['prediction']}")
    if "confidence" in result:
        print(f"Confidence        : {result['confidence']*100:.2f}%")

    if "mfcc_stats" in result:
        print("\n[MFCC Statistics]")
        for k, v in result["mfcc_stats"].items():
            print(f"  {k:10s}: {v:.4f}")

    print("=" * 60)


def make_json_safe(obj):
    """
    Recursively convert numpy objects to JSON-serializable types.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.generic):
        return obj.item()
    elif isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
    else:
        return obj


def export_json(result: Dict[str, Any], path: str):
    """
    Save analysis result to JSON file safely.
    """
    safe_result = make_json_safe(result)
    safe_result.pop("_data", None)  # remove raw arrays if present

    with open(path, "w") as f:
        json.dump(safe_result, f, indent=4)

    print(f"[INFO] Exported results to {path}")
