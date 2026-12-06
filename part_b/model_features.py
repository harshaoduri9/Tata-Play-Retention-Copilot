"""Shared deterministic subscriber feature construction for modelling and scoring."""
import pandas as pd
SNAPSHOT = pd.Timestamp("2026-03-31")
NUMERIC_FEATURES = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]

def build_features(subscribers, recharges):
    """Return one feature row per subscriber using only recharge history through the observation date."""
    s = subscribers.copy()
    r = recharges.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[(r.recharge_date <= SNAPSHOT) & (r.subscriber_id.isin(s.subscriber_id))]
    succ = r[r.status.eq("success")]
    counts = r.pivot_table(index="subscriber_id", columns="status", values="recharge_id", aggfunc="count", fill_value=0)
    for c in ("success", "failed"):
        if c not in counts: counts[c] = 0
    counts = counts.rename(columns={"success":"n_success_6m", "failed":"n_failed_6m"})[["n_success_6m", "n_failed_6m"]]
    last = succ.groupby("subscriber_id").recharge_date.max()
    s = s.set_index("subscriber_id").join(counts).join(last.rename("last_success"))
    s[["n_success_6m", "n_failed_6m"]] = s[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    s["recency_days"] = (SNAPSHOT - s.last_success).dt.days
    return s.reset_index()
