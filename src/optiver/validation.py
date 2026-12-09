"""Split complete trading days in chronological order."""

import pandas as pd


def split_days(frame: pd.DataFrame, validation_days: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "date_id" not in frame or frame["date_id"].isna().any():
        raise ValueError("Non-missing date_id is required for chronological validation")
    days = sorted(frame["date_id"].unique())
    if not 1 <= validation_days < len(days):
        raise ValueError("validation_days must leave at least one training day")
    cutoff = days[-validation_days]
    return frame.loc[frame["date_id"] < cutoff], frame.loc[frame["date_id"] >= cutoff]
