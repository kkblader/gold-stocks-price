from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "artifacts.joblib"

DEFAULT_FEATURES = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "return_1d",
    "hl_spread",
    "oc_change",
    "ma_5",
    "ma_20",
    "vol_ma_5",
]

_artifact = joblib.load(MODEL_FILE) if MODEL_FILE.exists() else None
if isinstance(_artifact, dict):
    _loaded_model = _artifact.get("pipeline")
    FEATURE_COLS = _artifact.get("feature_cols", DEFAULT_FEATURES)
else:
    _loaded_model = _artifact
    FEATURE_COLS = DEFAULT_FEATURES


def build_feature_row(row_dict: dict) -> dict:
    open_p = float(row_dict.get("Open", 30.0) or 0.0)
    high_p = float(row_dict.get("High", open_p) or 0.0)
    low_p = float(row_dict.get("Low", open_p) or 0.0)
    close_p = float(row_dict.get("Close", open_p) or 0.0)
    vol = float(row_dict.get("Volume", 0.0) or 0.0)

    ret_1d = float(row_dict.get("return_1d", 0.0) or 0.0)
    hl_spread = float(
        row_dict.get("hl_spread", ((high_p - low_p) / close_p) if close_p > 0 else 0.0) or 0.0
    )
    oc_change = float(
        row_dict.get("oc_change", ((close_p - open_p) / open_p) if open_p > 0 else 0.0) or 0.0
    )
    ma_5 = float(row_dict.get("ma_5", close_p) or close_p)
    ma_20 = float(row_dict.get("ma_20", close_p) or close_p)
    vol_ma_5 = float(row_dict.get("vol_ma_5", vol) or vol)

    return {
        "Open": open_p,
        "High": high_p,
        "Low": low_p,
        "Close": close_p,
        "Volume": vol,
        "return_1d": ret_1d,
        "hl_spread": hl_spread,
        "oc_change": oc_change,
        "ma_5": ma_5,
        "ma_20": ma_20,
        "vol_ma_5": vol_ma_5,
    }


def evaluate_gold_session(row_dict: dict, low_cutoff: float = 0.30, high_cutoff: float = 0.75) -> dict:
    feat = build_feature_row(row_dict)
    close_p = feat["Close"]

    if _loaded_model is not None:
        x_df = pd.DataFrame([[feat[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)
        pred_next_close = float(_loaded_model.predict(x_df)[0])
        tier = "Tier-1 (Deterministic ML)"
    else:
        pred_next_close = close_p * (1.0 + feat["return_1d"])
        tier = "Fallback (Run ml.py First)"

    expected_move_pct = ((pred_next_close - close_p) / close_p * 100.0) if close_p > 0 else 0.0

    vol_ratio = (feat["Volume"] / feat["vol_ma_5"]) if feat["vol_ma_5"] > 0 else 1.0
    raw_risk = (
        min(abs(feat["hl_spread"]) * 8.0, 0.45)
        + min(abs(feat["return_1d"]) * 12.0, 0.35)
        + min(max(vol_ratio - 1.0, 0.0) * 0.15, 0.20)
    )
    risk_prob = max(0.0, min(1.0, raw_risk))

    if risk_prob < low_cutoff:
        verdict = "LOW_RISK"
        action = "Normal Position / Hold"
        reasoning = (
            f"Intraday range ({feat['hl_spread']*100:.2f}%) and daily return ({feat['return_1d']*100:.2f}%) "
            "remain within routine gold trading bounds."
        )
    elif risk_prob > high_cutoff:
        verdict = "HIGH_VOLATILITY_RISK"
        action = "Reduce Size / Tight Risk Limits"
        reasoning = (
            f"Elevated volatility signals: spread {feat['hl_spread']*100:.2f}%, "
            f"1d return {feat['return_1d']*100:.2f}%, volume ratio {vol_ratio:.2f}x."
        )
    else:
        tier = "Tier-2 (Rule-Based Risk Engine)"
        verdict = "WATCH_VOLATILITY"
        action = "Monitor Breakout / Confirm Volume"
        reasoning = (
            f"Moderate volatility regime: 5d MA {feat['ma_5']:.4f} vs 20d MA {feat['ma_20']:.4f}, "
            f"volume ratio {vol_ratio:.2f}x."
        )

    return {
        "tier": tier,
        "predicted_next_close": round(pred_next_close, 4),
        "expected_move_pct": round(expected_move_pct, 2),
        "risk_probability": round(risk_prob, 4),
        "verdict": verdict,
        "action": action,
        "reasoning": reasoning,
    }