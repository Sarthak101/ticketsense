"""Download and prepare the cngchis/Support-Ticket-Router-12K-Cleaned dataset.

Saves local CSV and JSONL files for offline training, validation, and benchmarking.
"""

from pathlib import Path
import pandas as pd

SPLITS = {
    "train": "processed/train.jsonl",
    "validation": "processed/val.jsonl",
    "test": "processed/test.jsonl"
}
BASE_URL = "hf://datasets/cngchis/Support-Ticket-Router-12K-Cleaned/"

def download_and_prepare_dataset(output_dir: str = "data"):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("Downloading splits from Hugging Face: cngchis/Support-Ticket-Router-12K-Cleaned...")
    dfs = {}
    for split_name, rel_path in SPLITS.items():
        url = BASE_URL + rel_path
        print(f"  Fetching '{split_name}' from {url}...")
        df = pd.read_json(url, lines=True)
        # Standardize column naming
        df = df.rename(columns={"label": "category"})
        out_csv = out_dir / f"{split_name}.csv"
        df.to_csv(out_csv, index=False)
        dfs[split_name] = df
        print(f"  Saved {len(df):,} samples to {out_csv.resolve()}")
        
    # Combine for unified dataset
    combined_df = pd.concat([dfs["train"], dfs["validation"], dfs["test"]], ignore_index=True)
    combined_csv = out_dir / "support_tickets.csv"
    combined_df.to_csv(combined_csv, index=False)
    print(f"\nSaved combined dataset of {len(combined_df):,} tickets to {combined_csv.resolve()}")
    
    print("\nClass Distribution Across 6 Operational Categories:")
    for cat, count in combined_df["category"].value_counts().items():
        pct = (count / len(combined_df)) * 100
        print(f"  - {cat:16s}: {count:5d} ({pct:5.1f}%)")
        
    return combined_df

if __name__ == "__main__":
    download_and_prepare_dataset()
