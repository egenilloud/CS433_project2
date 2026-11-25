from pathlib import Path

import pandas as pd

# "None"/"none" (pas de saignement) restent du texte ;
# seules les cases vides deviennent NaN
READ_KWARGS = dict(keep_default_na=False, na_values=[""])

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def load_data(data_dir=RAW_DIR, version="raw"):
    """Charge les 3 tables (diary, metadata, calendar), brutes ou nettoyées."""
    data_dir = Path(data_dir)

    if version == "raw":
        diary = pd.read_csv(data_dir / "menstrual_cycles_data.csv", **READ_KWARGS)
        metadata = pd.read_csv(data_dir / "metadata.csv", **READ_KWARGS)
        calendar = pd.read_csv(data_dir / "calendar.csv" / "calendar.csv")

    elif version == "processed":
        diary = pd.read_csv(data_dir / "cleaned_diary.csv", index_col=0, **READ_KWARGS)
        metadata = pd.read_csv(
            data_dir / "cleaned_metadata.csv", index_col=0, **READ_KWARGS
        )
        calendar = pd.read_csv(data_dir / "cleaned_calendar.csv", index_col=0)

    else:
        raise ValueError(f"version doit être 'raw' ou 'processed', pas {version!r}")

    return diary, metadata, calendar


def load_merged(data_dir=PROCESSED_DIR):
    """Charge la table nettoyée diary + metadata (1 ligne = participante x jour)."""
    path = Path(data_dir) / "cleaned_merged.csv"
    return pd.read_csv(path, index_col=0, **READ_KWARGS)
