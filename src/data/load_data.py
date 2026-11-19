import pandas as pd


def load_data(data_dir="../../data/raw", version="raw"):
    if version == "raw":
        diary = pd.read_csv(
            f"{data_dir}/menstrual_cycles_data.csv",
            keep_default_na=False,
        )

        metadata = pd.read_csv(
            f"{data_dir}/metadata.csv",
            keep_default_na=False,
        )

        calendar = pd.read_csv(f"{data_dir}/calendar.csv/calendar.csv")

    elif version == "processed":
        diary = pd.read_csv(
            f"{data_dir}/cleaned_diary.csv",
            keep_default_na=False,
        )

        metadata = pd.read_csv(
            f"{data_dir}/cleaned_metadata.csv",
            keep_default_na=False,
        )

        calendar = pd.read_csv(f"{data_dir}/cleaned_calendar.csv")
    else:
        return None

    return diary, metadata, calendar
