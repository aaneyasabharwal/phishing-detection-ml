"""Create a SIMULATED batch of website indicators for demonstrating drift detection.

The batch is sampled from the training distribution of the current champion and then,
for the chosen indicators, a share of rows is forced to the phishing code (-1). The
output file name always contains "SIMULATED" so it cannot be mistaken for real data.

    python scripts/simulate_drift.py --features SSLfinal_State URL_of_Anchor --strength 0.5
    python -m networksecurity.monitoring.run_drift --csv monitoring/SIMULATED_drift_batch.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from networksecurity.config import Settings  # noqa: E402
from networksecurity.registry.model_store import ModelStore  # noqa: E402


def simulate(reference: dict, features: list[str], strength: float, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {}
    for name, info in reference["features"].items():
        p = np.asarray(info["proportions"], float)
        data[name] = rng.choice(info["categories"], size=n, p=p / p.sum())
    df = pd.DataFrame(data)
    for name in features:
        mask = rng.random(n) < strength
        df.loc[mask, name] = min(reference["features"][name]["categories"])
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", nargs="*", default=["SSLfinal_State", "URL_of_Anchor", "web_traffic"])
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    settings = Settings.from_env()
    store = ModelStore(settings.model_store_dir)
    champion = store.champion_version()
    if champion is None:
        sys.exit("No champion model: run python main.py first")
    reference = json.loads((store.version_dir(champion) / "reference_profile.json").read_text())
    df = simulate(reference, args.features, args.strength, args.rows, args.seed)
    out = settings.monitoring_dir / "SIMULATED_drift_batch.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} SIMULATED rows to {out}")


if __name__ == "__main__":
    main()
