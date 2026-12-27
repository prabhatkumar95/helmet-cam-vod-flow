#!/usr/bin/env python3
"""Create deterministic train/val/test CSVs grouped by ride date."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
CSV_PATH = SCRIPT_DIR / "video_stats.csv"
OUTPUT_DIR = SCRIPT_DIR / "dataset_splits" / "grouped" / "all"
SUMMARY_PATH = SCRIPT_DIR / "dataset_splits" / "grouped" / "split_summary.json"
SEED = 42
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
FILENAME_RE = re.compile(r"^H_VIDEO_\d{8}(\d{2})\d{4}_.*\.mp4$", re.IGNORECASE)


def largest_remainder_counts(n: int) -> dict[str, int]:
    """Allocate whole ride dates as close as possible to the requested ratios."""
    raw = {name: n * ratio for name, ratio in RATIOS.items()}
    counts = {name: int(np.floor(value)) for name, value in raw.items()}
    left = n - sum(counts.values())
    order = sorted(RATIOS, key=lambda name: (raw[name] - counts[name], RATIOS[name]), reverse=True)
    for name in order[:left]:
        counts[name] += 1
    return counts


def add_conditions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    paths = df["video_path"].astype(str).map(Path)
    df["ride_date"] = paths.map(lambda path: path.parent.name)

    def light_condition(row: pd.Series) -> str:
        match = FILENAME_RE.match(Path(str(row["video_path"])).name)
        if match:
            hour = int(match.group(1))
            if hour >= 19 or hour <= 5:
                return "night"
            if hour in (6, 18):
                return "twilight"
            return "day"
        return "night" if row["avg_brightness"] < 70 else "day"

    df["light_cond"] = df.apply(light_condition, axis=1)
    for metric, label in (("avg_movement", "movement_cond"), ("avg_traffic", "traffic_cond")):
        positive = df.loc[df[metric] > 0, metric]
        median = positive.median()
        df[label] = np.where(df[metric] > 0, np.where(df[metric] < median, f"low_{label.removesuffix('_cond')}", f"high_{label.removesuffix('_cond')}"), "zero")
    return df


def assign_dates(df: pd.DataFrame) -> dict[str, str]:
    """Seeded best-of-N swap search balancing clips and night share."""
    dates = df.groupby("ride_date").agg(
        clips=("video_path", "size"),
        night=("light_cond", lambda values: int((values == "night").sum())),
    )
    names = list(RATIOS)
    capacities = largest_remainder_counts(len(dates))
    targets = {name: len(df) * RATIOS[name] for name in names}
    global_night_share = float((df["light_cond"] == "night").mean())
    rng = np.random.default_rng(SEED)
    best_score = float("inf")
    best_assignment: dict[str, str] | None = None
    date_names = list(dates.index)
    date_clips = {date: int(dates.loc[date, "clips"]) for date in date_names}
    date_nights = {date: int(dates.loc[date, "night"]) for date in date_names}

    def score(current: dict[str, str]) -> float:
        clip_totals = {name: 0 for name in names}
        night_totals = {name: 0 for name in names}
        for date, name in current.items():
            clip_totals[name] += date_clips[date]
            night_totals[name] += date_nights[date]
        clip_error = sum(((clip_totals[name] - targets[name]) / len(df)) ** 2 for name in names)
        share_error = sum((night_totals[name] / clip_totals[name] - global_night_share) ** 2 for name in names)
        return clip_error + 2.0 * share_error

    # Start from exact-capacity random assignments, then anneal date swaps.
    slots = [name for name in names for _ in range(capacities[name])]
    for _ in range(120):
        rng.shuffle(slots)
        current = dict(zip(date_names, slots))
        current_score = score(current)
        for step in range(6000):
            first, second = rng.choice(len(date_names), size=2, replace=False)
            d1, d2 = date_names[int(first)], date_names[int(second)]
            if current[d1] == current[d2]:
                continue
            current[d1], current[d2] = current[d2], current[d1]
            candidate_score = score(current)
            temperature = 0.003 * (1.0 - step / 6000) + 0.00002
            if candidate_score <= current_score or rng.random() < np.exp((current_score - candidate_score) / temperature):
                current_score = candidate_score
            else:
                current[d1], current[d2] = current[d2], current[d1]
        if current_score < best_score:
            best_score, best_assignment = current_score, current.copy()

    assert best_assignment is not None
    return best_assignment


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    required = {"video_path", "avg_brightness", "avg_movement", "avg_traffic"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = df.loc[~((df["avg_brightness"] == 0) & (df["avg_movement"] == 0) & (df["avg_traffic"] == 0))].copy()
    df = add_conditions(df)
    if df["ride_date"].isna().any() or (df["ride_date"] == "").any():
        raise ValueError("Every video_path must have a parent directory ride date")

    assignment = assign_dates(df)
    df["split"] = df["ride_date"].map(assignment)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"seed": SEED, "date_allocation": largest_remainder_counts(len(assignment)), "splits": {}}
    split_frames: dict[str, pd.DataFrame] = {}
    for name in RATIOS:
        part = df.loc[df["split"] == name].drop(columns=["split"]).copy()
        split_frames[name] = part
        part.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
        light_counts = part["light_cond"].value_counts()
        summary["splits"][name] = {
            "clip_count": int(len(part)),
            "unique_date_count": int(part["ride_date"].nunique()),
            "night_count": int(light_counts.get("night", 0)),
            "twilight_count": int(light_counts.get("twilight", 0)),
            "day_count": int(light_counts.get("day", 0)),
        }
    df.drop(columns=["split"]).to_csv(OUTPUT_DIR / "full_stats.csv", index=False)

    date_sets = {name: set(part["ride_date"]) for name, part in split_frames.items()}
    overlap_checks = {
        "train_intersect_val_is_empty": not bool(date_sets["train"] & date_sets["val"]),
        "train_intersect_test_is_empty": not bool(date_sets["train"] & date_sets["test"]),
        "val_intersect_test_is_empty": not bool(date_sets["val"] & date_sets["test"]),
    }
    summary["overlap_checks"] = overlap_checks
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not all(overlap_checks.values()):
        raise AssertionError(f"Ride-date overlap found: {overlap_checks}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
