from pathlib import Path

import pandas as pd

# TODO maybe to remove? should be placed in the load
# "None"/"none" (pas de saignement) restent du texte ;
# seules les cases vides deviennent NaN
READ_KWARGS = dict(keep_default_na=False, na_values=[""])

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def load_data(data_dir=RAW_DIR, version="raw"):
    """Load 3 tables, raw or processed."""
    data_dir = Path(data_dir)

    if version == "raw":
        diary = pd.read_csv(data_dir / "menstrual_cycles_data.csv", **READ_KWARGS)
        metadata = pd.read_csv(data_dir / "metadata.csv", **READ_KWARGS)
        #calendar = pd.read_csv(data_dir / "calendar.csv" / "calendar.csv")
        calendar_path = data_dir / "calendar.csv"
        if calendar_path.is_dir():                  # ancienne structure : calendar.csv/calendar.csv
            calendar_path = calendar_path / "calendar.csv"
        calendar = pd.read_csv(calendar_path)

    elif version == "processed":
        diary = pd.read_csv(data_dir / "cleaned_diary.csv", index_col=0, **READ_KWARGS)
        metadata = pd.read_csv(
            data_dir / "cleaned_metadata.csv", index_col=0, **READ_KWARGS
        )
        calendar = pd.read_csv(data_dir / "cleaned_calendar.csv", index_col=0)

    else:
        raise ValueError(f"Version must be 'raw' or 'processed', not {version!r}")

    return diary, metadata, calendar


def load_merged(data_dir=PROCESSED_DIR):
    """Load processed table diary + metadata (1 line = participant x day)."""
    path = Path(data_dir) / "cleaned_merged.csv"
    return pd.read_csv(path, index_col=0, **READ_KWARGS)


def save_processed(out_dir, diary, metadata, calendar, merged):
    """Saves 4 processed tables (read by load_data / load_merged)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    diary.to_csv(out_dir / "cleaned_diary.csv")
    metadata.to_csv(out_dir / "cleaned_metadata.csv")
    calendar.to_csv(out_dir / "cleaned_calendar.csv")
    merged.to_csv(out_dir / "cleaned_merged.csv")
    return out_dir
