"""Features available at the current auction timestamp, without future rows."""

import numpy as np
import pandas as pd

RAW_FEATURES = (
    "stock_id",
    "seconds_in_bucket",
    "imbalance_size",
    "imbalance_buy_sell_flag",
    "reference_price",
    "matched_size",
    "far_price",
    "near_price",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "wap",
)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Preserve row order and use an explicit allowlist to exclude labels and IDs."""
    missing = sorted(set(RAW_FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing input columns: {', '.join(missing)}")
    features = frame.loc[:, list(RAW_FEATURES)].astype("float32").copy()
    features["spread"] = features["ask_price"] - features["bid_price"]
    liquidity = features["bid_size"] + features["ask_size"]
    features["book_imbalance"] = (features["bid_size"] - features["ask_size"]) / liquidity
    total_size = features["imbalance_size"] + features["matched_size"]
    features["auction_imbalance"] = features["imbalance_size"] / total_size
    features["signed_imbalance"] = features["imbalance_size"] * features["imbalance_buy_sell_flag"]
    features["wap_reference_gap"] = features["wap"] - features["reference_price"]
    # LightGBM handles missing values; zero denominators must never become infinity.
    return features.replace([np.inf, -np.inf], np.nan)
