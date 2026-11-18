import pandas as pd


def load_data(data_dir="../../data/raw"):
    diary = pd.read_csv(
        f"{data_dir}/menstrual_cycles_data.csv",
        keep_default_na=False,
    )

    metadata = pd.read_csv(
        f"{data_dir}/metadata.csv",
        keep_default_na=False,
    )

    calendar = pd.read_csv(f"{data_dir}/calendar.csv/calendar.csv")

    return diary, metadata, calendar
