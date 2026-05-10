import os
import shutil
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path

# Paths
SCRIPT_DIR = Path(__file__).parent.absolute()
CSV_PATH = SCRIPT_DIR / "video_stats.csv"
OUTPUT_ROOT = SCRIPT_DIR / "dataset_splits"

# Define nested stages
STAGES = [100, 500, "all"]

def select_nested_subsets(df, target_sizes):
    """
    Selects nested subsets from the dataframe.
    Larger subsets will always contain the smaller ones.
    """
    # 1. Categorize
    brightness_median = df['avg_brightness'].median()
    df['light_cond'] = pd.cut(df['avg_brightness'], bins=[-np.inf, brightness_median, np.inf], labels=['night_or_dark', 'day'])
    
    movement_median = df['avg_movement'].median()
    df['movement_cond'] = pd.cut(df['avg_movement'], bins=[-np.inf, movement_median, np.inf], labels=['low_movement', 'high_movement'])
    
    traffic_median = df['avg_traffic'].median()
    df['traffic_cond'] = pd.cut(df['avg_traffic'], bins=[-np.inf, traffic_median, np.inf], labels=['low_traffic', 'high_traffic'])

    df['category'] = df['light_cond'].astype(str) + "_" + df['movement_cond'].astype(str) + "_" + df['traffic_cond'].astype(str)
    
    # Sort target sizes (excluding "all")
    numeric_targets = sorted([t for t in target_sizes if isinstance(t, int)])
    
    subsets = {}
    prev_indices = pd.Index([])
    
    for target in numeric_targets:
        if target > len(df):
            target = len(df)
            
        remaining_needed = target - len(prev_indices)
        if remaining_needed <= 0:
            subsets[target] = df.loc[prev_indices]
            continue
            
        # Sample from what hasn't been picked yet
        pool = df[~df.index.isin(prev_indices)]
        
        # We try to keep the overall distribution of the 'target' size stratified
        # But we must include prev_indices. So we calculate what the 'target' distribution
        # SHOULD look like, and subtract what we already have.
        
        cat_counts_full = df['category'].value_counts(normalize=True)
        target_cat_dist = (cat_counts_full * target).round().astype(int)
        
        # Current distribution in prev_indices
        if not prev_indices.empty:
            current_cat_counts = df.loc[prev_indices, 'category'].value_counts()
        else:
            current_cat_counts = pd.Series(0, index=cat_counts_full.index)
            
        new_samples_indices = []
        for cat, target_n in target_cat_dist.items():
            current_n = current_cat_counts.get(cat, 0)
            needed_n = max(0, target_n - current_n)
            
            cat_pool = pool[pool['category'] == cat]
            if not cat_pool.empty:
                n_to_pick = min(needed_n, len(cat_pool))
                new_samples_indices.extend(cat_pool.sample(n=n_to_pick, random_state=42).index.tolist())
        
        # Fill any remaining gap due to rounding or small categories
        current_selection_indices = prev_indices.tolist() + new_samples_indices
        gap = target - len(current_selection_indices)
        if gap > 0:
            still_remaining_pool = df[~df.index.isin(current_selection_indices)]
            if not still_remaining_pool.empty:
                extra = still_remaining_pool.sample(n=min(gap, len(still_remaining_pool)), random_state=42).index.tolist()
                current_selection_indices.extend(extra)
        
        prev_indices = pd.Index(current_selection_indices)
        subsets[target] = df.loc[prev_indices]
        
    if "all" in target_sizes:
        subsets["all"] = df
        
    return subsets

def create_splits_for_subset(subset_df, output_dir, name, train_ratio=0.7, val_ratio=0.15):
    print(f"\n--- Creating Splits for '{name}' (Size: {len(subset_df)}) ---")
    
    # Stratified split
    try:
        train_df, temp_df = train_test_split(subset_df, test_size=(1-train_ratio), random_state=42, stratify=subset_df['category'])
        test_ratio_relative = (1 - train_ratio - val_ratio) / (1 - train_ratio)
        val_df, test_df = train_test_split(temp_df, test_size=test_ratio_relative, random_state=42, stratify=temp_df['category'])
    except:
        train_df, temp_df = train_test_split(subset_df, test_size=(1-train_ratio), random_state=42)
        test_ratio_relative = (1 - train_ratio - val_ratio) / (1 - train_ratio)
        val_df, test_df = train_test_split(temp_df, test_size=test_ratio_relative, random_state=42)

    for split_name, split_df in zip(['train', 'val', 'test'], [train_df, val_df, test_df]):
        split_path = output_dir / split_name
        split_path.mkdir(parents=True, exist_ok=True)
        
        # We don't copy files for the 'all' set to save space, just save CSVs
        # unless it's the smaller representative ones. Actually, let's just save CSVs for all
        # and only copy files if the user wants to train on a specific subset.
        # But to follow previous logic, let's copy files for the specific numeric subsets.
        
        if isinstance(name, int):
            print(f"Copying {len(split_df)} videos to {split_path}...")
            for _, row in split_df.iterrows():
                src = Path(row['video_path'])
                if src.exists():
                    dst = split_path / f"{src.parent.name}_{src.name}"
                    if not dst.exists():
                        shutil.copy2(src, dst)
        
        split_df.to_csv(output_dir / f"{split_name}.csv", index=False)

    subset_df.to_csv(output_dir / "full_subset_stats.csv", index=False)
    print(f"Splits for '{name}' saved to {output_dir}")

def main():
    df = pd.read_csv(CSV_PATH)
    subsets = select_nested_subsets(df, STAGES)
    
    for name, subset_df in subsets.items():
        subset_dir = OUTPUT_ROOT / str(name)
        create_splits_for_subset(subset_df, subset_dir, name)

if __name__ == "__main__":
    main()
