from __future__ import annotations

from pathlib import Path

import kagglehub

ROOT = Path(__file__).resolve().parents[1]
DATASET = "olistbr/brazilian-ecommerce"
TARGET = ROOT / "data" / "raw" / "olist"


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    path = kagglehub.dataset_download(
        DATASET,
        output_dir=str(TARGET),
        force_download=False,
    )
    print(f"Olist files available at: {path}")


if __name__ == "__main__":
    main()
