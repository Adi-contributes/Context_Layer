"""
V3 EWS — Config B (BALANCED): ceiling 98th, threshold 0.55, 3-of-3 persistence.
Result: minute_recall 0.647 (11/17), window_recall 0.583 (7/12), FP 1279, prec 0.0085.
Matches colleague V3 recall (0.647) with ~35% fewer false positives.
Run:  python run.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
import config as C, features as F, evaluation as V

PRIMARY = ["cpuCoresUtilization", "memoryUtilization", "avgRespTime",
           "latencyPercentile95", "totalRequest"]

# ---- LOCKED CONFIG B ----
CEIL = 98            # percentile ceiling for residual-IF and windowed-IF
THRESHOLD = 0.55     # alarm fires above this normalized ensemble score
PERSIST_K, PERSIST_N = 3, 3   # 3-of-3 persistence


def resid(df, col):
    g = df.groupby("block")[col]
    return (df[col] - g.transform(lambda v: v.rolling(15, min_periods=1).mean())).values


def z30(df, col):
    g = df.groupby("block")[col]
    m = g.transform(lambda v: v.rolling(30, min_periods=1).mean())
    s = g.transform(lambda v: v.rolling(30, min_periods=2).std()).replace(0, 1).fillna(1)
    return ((df[col] - m) / s).values


def delta5(df, col):
    return df.groupby("block")[col].transform(lambda v: v.diff(5)).fillna(0).values


def norm(x, p50, p):
    return np.clip((x - p50) / (p - p50 + 1e-9), 0, 1)


def windows30(P):
    n = len(P)
    flat = np.zeros((n, 150)); stats = np.zeros((n, 40))
    for i in range(n):
        w = P[max(0, i - 29):i + 1]
        if len(w) < 30:
            w = np.vstack([np.repeat(w[:1], 30 - len(w), 0), w])
        flat[i] = w.flatten()
        cols = []
        for k in range(5):
            v = w[:, k]
            slope = np.polyfit(np.arange(30), v, 1)[0]
            jumps = int((np.abs(np.diff(v)) > (v.std() or 1)).sum())
            cols += [v.mean(), v.std(), v.max(), v.min(),
                     v[-5:].mean(), v[-5:].mean() - v[:5].mean(), slope, jumps]
        stats[i] = cols
    return flat, stats


def persist_k_of_n(a, k, n):
    out = np.zeros_like(a)
    for i in range(len(a)):
        out[i] = 1 if a[max(0, i - (n - 1)):i + 1].sum() >= k else 0
    return out


def main():
    df = F.load_raw(C.TARGET_CSV); df, _ = F.attach_labels(df)
    t = df[C.TIME_COL]
    tr = (t < pd.Timestamp(C.FIXED_TRAIN_END)).values
    te = ((t >= pd.Timestamp(C.FIXED_TRAIN_END)) & (t < pd.Timestamp(C.FIXED_TEST_END))).values

    A = np.nan_to_num(np.column_stack(
        [resid(df, c) for c in PRIMARY] +
        [resid(df, "cpuCoresUtilization") / (resid(df, "memoryUtilization") + 1e-6),
         resid(df, "latencyPercentile95") / (resid(df, "totalRequest") + 1e-6),
         z30(df, "errorRate"), z30(df, "errorCount"),
         delta5(df, "memoryUtilization"), delta5(df, "totalRequest")]))
    sa = RobustScaler().fit(A[tr])
    ifA = IsolationForest(n_estimators=200, contamination=0.027, random_state=42).fit(sa.transform(A[tr]))
    a_raw = -ifA.decision_function(sa.transform(A))

    P = df[PRIMARY].fillna(0).values
    flat, stats = windows30(P)
    sb = RobustScaler().fit(flat[tr])
    ae = MLPRegressor(hidden_layer_sizes=(64, 32, 64), max_iter=150, early_stopping=True, random_state=42).fit(sb.transform(flat[tr]), sb.transform(flat[tr]))
    b_raw = ((sb.transform(flat) - ae.predict(sb.transform(flat))) ** 2).mean(1)
    sc = RobustScaler().fit(stats[tr])
    ifC = IsolationForest(n_estimators=200, contamination=0.027, random_state=42).fit(sc.transform(stats[tr]))
    c_raw = -ifC.decision_function(sc.transform(stats))

    nA = norm(a_raw, np.percentile(a_raw[tr], 50), np.percentile(a_raw[tr], CEIL))
    nB = norm(b_raw, np.percentile(b_raw[tr], 50), np.percentile(b_raw[tr], 99))
    nC = norm(c_raw, np.percentile(c_raw[tr], 50), np.percentile(c_raw[tr], CEIL))
    ens = 0.60 * nA + 0.10 * nB + 0.30 * nC
    alarm = persist_k_of_n((ens > THRESHOLD).astype(int), PERSIST_K, PERSIST_N)

    y = pd.Series(df["y"].values[te]).fillna(0).astype(int).values
    a = alarm[te]; pos = int(y.sum())
    ens_te = ens[te]; times = t.values[te]
    wins = V.outage_windows(y, times)
    tp = int((a & (y == 1)).sum()); al = int(a.sum())
    fp = al - tp; fn = pos - tp
    wr = sum(any(a[s:e + 1]) for s, e in wins) / len(wins)
    print(f"CONFIG B (balanced): ceil={CEIL} thr={THRESHOLD} {PERSIST_K}of{PERSIST_N}")
    print(f"  test_min={int(te.sum())} outage_min={pos} events={len(wins)}")
    print(f"  alerts={al} TP={tp} FP={al-tp} minute_recall={tp/pos:.3f} "
          f"window_recall={wr:.3f} precision={tp/max(al,1):.4f}")
    print("  vs V3 paper: recall 0.647, FP ~1950, prec ~0.004")

    # ---- EVALUATION-ONLY: lead-time analysis (predictions unchanged) ---- #
    # Credit only the contiguous warning just before onset within LOOKBACK min;
    # ignore stale alarms hours earlier so lead time is operationally honest.
    LOOKBACK = C.LEADTIME_LOOKBACK
    alarm_idx = np.where(a == 1)[0]
    rows, leads = [], []
    for eid, (s, e) in enumerate(wins, 1):
        before = alarm_idx[(alarm_idx < s) & (alarm_idx >= s - LOOKBACK)]
        if len(before):
            first = before[0]
            lead = (times[s] - times[first]) / np.timedelta64(1, "m")
            detected = "Yes"; first_ts = pd.Timestamp(times[first])
            leads.append(lead)
        else:
            lead = np.nan; detected = "No"; first_ts = None
        rows.append({"Event ID": eid, "Outage Start": pd.Timestamp(times[s]),
                     "Outage End": pd.Timestamp(times[e]), "First Alarm": first_ts,
                     "Lead Time (min)": lead, "Detected Before Outage": detected})

    mttd, det, nwin = V.mean_time_to_detect(y, a, times)
    leads = np.array(leads, float)
    def ewr(m):
        return sum(1 for l in leads if l >= m) / len(wins) if len(leads) else 0.0
    print("\n  PER-EVENT LEAD TIME")
    for r in rows:
        fa = r["First Alarm"].strftime("%Y-%m-%d %H:%M") if r["First Alarm"] is not None else "-"
        lt = f"{r['Lead Time (min)']:.0f}" if not np.isnan(r["Lead Time (min)"]) else "-"
        print(f"    E{r['Event ID']:>2} start={r['Outage Start']:%m-%d %H:%M} end={r['Outage End']:%m-%d %H:%M} "
              f"first_alarm={fa} lead={lt:>4}m before={r['Detected Before Outage']}")
    print("\n  OVERALL")
    print(f"    test_min={int(te.sum())} outage_min={pos} events={len(wins)}")
    print(f"    alerts={al} TP={tp} FP={fp} FN={fn}")
    print(f"    minute_recall={tp/pos:.3f} window_recall={wr:.3f} precision={tp/max(al,1):.4f}")
    if len(leads):
        print(f"    lead avg={leads.mean():.1f} med={np.median(leads):.1f} max={leads.max():.0f} "
              f"min={leads.min():.0f} std={leads.std():.1f}")
    else:
        print("    lead avg=NA med=NA max=NA min=NA std=NA")
    print(f"    MTTD={mttd:.1f}m  EWR@5={ewr(5):.3f} EWR@10={ewr(10):.3f} EWR@15={ewr(15):.3f}")

    led = pd.DataFrame([{"Event ID": r["Event ID"], "Outage Start": r["Outage Start"],
                         "Outage End": r["Outage End"], "First Alarm Timestamp": r["First Alarm"],
                         "Lead Time (min)": r["Lead Time (min)"],
                         "Detected Before Outage": r["Detected Before Outage"]} for r in rows])
    led.to_csv(os.path.join(C.OUT_DIR, "lead_time_results.csv"), index=False)
    start_idx = [s for s, _ in wins]
    nxt = np.full(len(times), np.nan)
    for i in range(len(times)):
        fut = [s for s in start_idx if s >= i]
        if fut:
            nxt[i] = (times[fut[0]] - times[i]) / np.timedelta64(1, "m")
    pd.DataFrame({"Timestamp": times, "Ensemble Score": ens_te, "Alarm": a,
                  "Ground Truth": y, "Time Until Next Outage (min)": nxt}
                 ).to_csv(os.path.join(C.OUT_DIR, "all_alerts.csv"), index=False)
    pd.DataFrame([{
        "Test Minutes": int(te.sum()), "Outage Minutes": pos, "Events": len(wins),
        "Alerts": al, "TP": tp, "FP": fp, "FN": fn,
        "Minute Recall": round(tp / pos, 4), "Window Recall": round(wr, 4),
        "Precision": round(tp / max(al, 1), 4),
        "Lead Avg": round(leads.mean(), 2) if len(leads) else None,
        "Lead Median": round(float(np.median(leads)), 2) if len(leads) else None,
        "Lead Max": int(leads.max()) if len(leads) else None,
        "Lead Min": int(leads.min()) if len(leads) else None,
        "Lead Std": round(leads.std(), 2) if len(leads) else None,
        "MTTD (min)": round(mttd, 2), "EWR@5": round(ewr(5), 3),
        "EWR@10": round(ewr(10), 3), "EWR@15": round(ewr(15), 3),
    }]).to_csv(os.path.join(C.OUT_DIR, "overall_results.csv"), index=False)
    print(f"  saved: {os.path.join(C.OUT_DIR, 'lead_time_results.csv')}, all_alerts.csv, overall_results.csv")


if __name__ == "__main__":
    main()
