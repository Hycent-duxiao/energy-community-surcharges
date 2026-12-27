"""Where the trained models are: the ones of the package (models/), or the monthly versions of an own run of scripts/timeline.py."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def model_file(method: str, rep: int, version: int = 12, root=None) -> Path:
    """version 0: pretrained; 12: after the adaptation year, used in the evaluation; 1-11: only in an own run (``root``)."""
    if version in (0, 12):
        return ROOT / "models" / f"{method}_{'2016' if version == 0 else '2017-12'}_r{rep}.pt"
    return Path(root, f"r{rep}", "year2017", method, f"daily/full_month_warm_m10/r{rep}/v{version}/model.pt")
