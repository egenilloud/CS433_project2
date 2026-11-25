"""Nettoie les données brutes et sauvegarde les tables dans data/processed/.

Usage (depuis la racine du projet, environnement activé) :
    python scripts/prepare_data.py
    python scripts/prepare_data.py --raw-dir data/raw --out-dir data/processed

N'affiche que des agrégats, jamais de lignes de participantes.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.clean_data import clean  # noqa: E402
from src.data.load_data import PROCESSED_DIR, RAW_DIR, load_data  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=RAW_DIR)
    parser.add_argument("--out-dir", default=PROCESSED_DIR)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    diary, metadata, calendar = load_data(args.raw_dir, version="raw")
    cleaned_diary, merged, stats = clean(diary, metadata)

    cleaned_diary.to_csv(out_dir / "cleaned_diary.csv")
    metadata.to_csv(out_dir / "cleaned_metadata.csv")
    calendar.to_csv(out_dir / "cleaned_calendar.csv")
    merged.to_csv(out_dir / "cleaned_merged.csv")

    print("Nettoyage terminé :")
    for key, value in stats.items():
        print(f"  {key} : {value}")
    print(f"Fichiers écrits dans {out_dir}")


if __name__ == "__main__":
    main()
