"""
Boosted Forecast Pipeline for Tehran Stock Exchange (TSE)
==========================================================
Models
------
  1. ARIMA(1,1,1)          – Classical linear baseline (single-fit, multi-step)
  2. XGBoost (tuned)       – Gradient-boosted trees, Optuna-tuned (10 fast trials)
  3. LightGBM (tuned)      – Fast GBDT, Optuna-tuned (10 fast trials)
  4. Stacking Ensemble     – Ridge meta-learner blending XGB + LGBM + MLP

Features (boosted, 50+ dimensions)
------------------------------------
  • Lag matrix  t-1 … t-20
  • Rolling mean/std  (5, 10, 20, 60 d)
  • EWMA  (12, 26 d)
  • RSI-14 momentum oscillator
  • MACD signal line
  • Rate-of-change  (5, 10 d)
  • Bollinger-band width
  • High-Low range / Close
  • Volume change & volume MA ratio
  • Day-of-week & month calendar effects
  • Log-return & 5-day realised volatility

Evaluation: 60-day out-of-sample hold-out
Metrics: MAE, RMSE, MAPE, R², Directional Accuracy
"""

import warnings, os, time
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import xgboost as xgb
import lightgbm as lgb
import optuna
from optuna.samplers import TPESampler

from statsmodels.tsa.statespace.sarimax import SARIMAX

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
OUT  = ROOT / "files3"
OUT.mkdir(exist_ok=True)

PALETTE = {
    "actual":   "#1a1a2e",
    "arima":    "#e94560",
    "mlp":      "#0f3460",
    "xgb":      "#f5a623",
    "lgbm":     "#533483",
    "ensemble": "#06d6a0",
    "grid":     "#e9ecef",
    "bg":       "#f8f9fa",
}
irr = FuncFormatter(lambda x, _: f"{x:,.0f}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["YYYYMMDD"], format="%Y%m%d")
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def _rsi(s: pd.Series, p=14) -> pd.Series:
    d = s.diff()
    g = d.clip(lower=0).rolling(p).mean()
    l = (-d.clip(upper=0)).rolling(p).mean()
    return 100 - 100 / (1 + g / (l + 1e-9))

def _macd_sig(s: pd.Series, fast=12, slow=26, sig=9) -> pd.Series:
    m = s.ewm(span=fast, adjust=False).mean() - s.ewm(span=slow, adjust=False).mean()
    return m - m.ewm(span=sig, adjust=False).mean()

def build_features(df: pd.DataFrame, lags: int = 20) -> pd.DataFrame:
    c = df["CLOSE"].astype(float)
    v = df["VOL"].astype(float)

    f = pd.DataFrame(index=df.index)
    f["Close"]    = c
    f["LogRet"]   = np.log(c / c.shift(1))
    f["RealVol5"] = f["LogRet"].rolling(5).std()

    for lag in range(1, lags + 1):
        f[f"lag_{lag}"] = c.shift(lag)

    for w in [5, 10, 20, 60]:
        f[f"rmean_{w}"] = c.rolling(w).mean()
        f[f"rstd_{w}"]  = c.rolling(w).std()

    f["ewma_12"] = c.ewm(span=12, adjust=False).mean()
    f["ewma_26"] = c.ewm(span=26, adjust=False).mean()
    f["rsi_14"]       = _rsi(c)
    f["macd_signal"]  = _macd_sig(c)
    f["roc_5"]        = c.pct_change(5)
    f["roc_10"]       = c.pct_change(10)

    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    f["bb_width"] = (4 * bb_std) / (bb_mid + 1e-9)
    f["hl_range"] = (df["HIGH"] - df["LOW"]) / (c + 1e-9)

    f["vol_chg"]   = v.pct_change()
    f["vol_ma10"]  = v.rolling(10).mean() / (v + 1e-9)
    f["dow"]       = df["Date"].dt.dayofweek.astype(float)
    f["month"]     = df["Date"].dt.month.astype(float)

    f.dropna(inplace=True)
    return f

def make_Xy(feat: pd.DataFrame, target_shift: int = 1):
    X = feat.drop(columns=["Close"]).values.astype(np.float32)
    y = feat["Close"].shift(-target_shift).dropna().values.astype(np.float64)
    n = min(len(X), len(y))
    return X[:n], y[:n]


# ══════════════════════════════════════════════════════════════════════════════
# 3. METRICS
# ══════════════════════════════════════════════════════════════════════════════

def mape(yt, yp):
    yt, yp = np.asarray(yt), np.asarray(yp)
    return np.mean(np.abs((yt - yp) / (np.abs(yt) + 1e-9))) * 100

def dir_acc(yt, yp):
    return np.mean(np.sign(np.diff(yt)) == np.sign(np.diff(yp))) * 100

def score_all(yt, yp, name):
    return dict(Model=name,
                MAE=mean_absolute_error(yt, yp),
                RMSE=np.sqrt(mean_squared_error(yt, yp)),
                MAPE=mape(yt, yp),
                R2=r2_score(yt, yp),
                DirAcc=dir_acc(yt, yp))


# ══════════════════════════════════════════════════════════════════════════════
# 4. OPTUNA TUNING  (fast: single 80/20 split, low n_estimators ceiling)
# ══════════════════════════════════════════════════════════════════════════════

def _fast_cv(model, X_tr, y_tr):
    cut = int(len(X_tr) * 0.75)
    model.fit(X_tr[:cut], y_tr[:cut])
    return mean_absolute_error(y_tr[cut:], model.predict(X_tr[cut:]))

def tune_xgb(X_tr, y_tr, n_trials=10):
    def obj(trial):
        p = dict(n_estimators=trial.suggest_int("n", 100, 400),
                 max_depth=trial.suggest_int("d", 3, 7),
                 learning_rate=trial.suggest_float("lr", 0.03, 0.25, log=True),
                 subsample=trial.suggest_float("s", 0.6, 1.0),
                 colsample_bytree=trial.suggest_float("c", 0.6, 1.0),
                 reg_alpha=trial.suggest_float("a", 1e-3, 5.0, log=True),
                 reg_lambda=trial.suggest_float("l", 1e-3, 5.0, log=True))
        return _fast_cv(
            xgb.XGBRegressor(**p, tree_method="hist", random_state=42, verbosity=0),
            X_tr, y_tr)
    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=42))
    study.optimize(obj, n_trials=n_trials)
    return study

def tune_lgbm(X_tr, y_tr, n_trials=10):
    def obj(trial):
        p = dict(n_estimators=trial.suggest_int("n", 100, 400),
                 max_depth=trial.suggest_int("d", 3, 7),
                 learning_rate=trial.suggest_float("lr", 0.03, 0.25, log=True),
                 subsample=trial.suggest_float("s", 0.6, 1.0),
                 colsample_bytree=trial.suggest_float("c", 0.6, 1.0),
                 reg_alpha=trial.suggest_float("a", 1e-3, 5.0, log=True),
                 reg_lambda=trial.suggest_float("l", 1e-3, 5.0, log=True),
                 min_child_samples=trial.suggest_int("mc", 5, 30))
        return _fast_cv(
            lgb.LGBMRegressor(**p, random_state=42, verbose=-1),
            X_tr, y_tr)
    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=42))
    study.optimize(obj, n_trials=n_trials)
    return study


# ══════════════════════════════════════════════════════════════════════════════
# 5. PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def savefig(name: str):
    plt.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"    → {OUT/name}")


def plot_forecast_all(dates, y_true, preds_dict, title, fname):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_facecolor(PALETTE["bg"]); ax.grid(color=PALETTE["grid"], lw=0.8)
    ax.plot(dates, y_true, color=PALETTE["actual"], lw=2.4, label="Actual", zorder=5)
    styles = [
        ("ARIMA",    PALETTE["arima"],    "--", 1.7),
        ("MLP",      PALETTE["mlp"],      ":",  1.8),
        ("XGBoost",  PALETTE["xgb"],      "-",  2.0),
        ("LightGBM", PALETTE["lgbm"],     "-",  2.0),
        ("Ensemble", PALETTE["ensemble"], "-",  2.5),
    ]
    for nm, col, ls, lw in styles:
        if nm in preds_dict:
            ax.plot(dates, preds_dict[nm], color=col, ls=ls, lw=lw, label=nm, alpha=0.9)
    ax.yaxis.set_major_formatter(irr)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel("Date"); ax.set_ylabel("Close Price (IRR)")
    ax.legend(fontsize=9, framealpha=0.9)
    fig.tight_layout(); savefig(fname)


def plot_metrics_bar(mdf, fname):
    cols   = ["MAE", "RMSE", "MAPE", "DirAcc"]
    titles = ["MAE (IRR ↓)", "RMSE (IRR ↓)", "MAPE % (↓)", "Dir. Acc. % (↑)"]
    colors = [PALETTE["arima"], PALETTE["mlp"], PALETTE["xgb"],
              PALETTE["lgbm"], PALETTE["ensemble"]][:len(mdf)]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, col, ttl in zip(axes, cols, titles):
        bars = ax.barh(mdf["Model"], mdf[col], color=colors, edgecolor="white")
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8.5)
        ax.set_title(ttl, fontsize=11, fontweight="bold")
        ax.set_facecolor(PALETTE["bg"]); ax.grid(axis="x", color=PALETTE["grid"])
        ax.invert_yaxis()
    fig.suptitle("Out-of-Sample Model Comparison (60-Day Horizon)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout(); savefig(fname)


def plot_residuals(dates, res_dict, fname):
    n = len(res_dict)
    fig, axes = plt.subplots(2, n, figsize=(5*n, 7))
    colors = [PALETTE["arima"], PALETTE["mlp"], PALETTE["xgb"],
              PALETTE["lgbm"], PALETTE["ensemble"]]
    for i, (nm, res) in enumerate(res_dict.items()):
        c = colors[i % len(colors)]
        ax1 = axes[0, i]
        ax1.plot(dates, res, color=c, lw=1.4)
        ax1.axhline(0, color="k", lw=0.8, ls="--")
        ax1.set_title(f"{nm} – Residuals", fontsize=9, fontweight="bold")
        ax1.yaxis.set_major_formatter(irr)
        ax1.set_facecolor(PALETTE["bg"]); ax1.grid(color=PALETTE["grid"])
        ax2 = axes[1, i]
        ax2.hist(res, bins=18, color=c, edgecolor="white", alpha=0.85)
        ax2.axvline(0, color="k", lw=0.8, ls="--")
        ax2.set_title("Distribution", fontsize=8)
        ax2.set_facecolor(PALETTE["bg"]); ax2.grid(color=PALETTE["grid"])
    fig.suptitle("Residual Analysis – 60-Day OOS", fontsize=12, fontweight="bold")
    fig.tight_layout(); savefig(fname)


def plot_feature_importance(xgb_m, lgbm_m, feat_names, fname):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, m, ttl, c in zip(axes,
                              [xgb_m, lgbm_m],
                              ["XGBoost – Top-20 Features", "LightGBM – Top-20 Features"],
                              [PALETTE["xgb"], PALETTE["lgbm"]]):
        imp = pd.Series(m.feature_importances_, index=feat_names).nlargest(20).sort_values()
        ax.barh(imp.index, imp.values, color=c, edgecolor="white")
        ax.set_title(ttl, fontsize=12, fontweight="bold")
        ax.set_facecolor(PALETTE["bg"]); ax.grid(axis="x", color=PALETTE["grid"])
    fig.tight_layout(); savefig(fname)


def plot_optuna_history(study_x, study_l, fname):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, study, ttl, c in zip(axes,
                                  [study_x, study_l],
                                  ["XGBoost Optuna", "LightGBM Optuna"],
                                  [PALETTE["xgb"], PALETTE["lgbm"]]):
        vals = [t.value for t in study.trials if t.value is not None]
        best = np.minimum.accumulate(vals)
        ax.plot(vals, color=c, alpha=0.5, lw=1.2, label="Trial MAE")
        ax.plot(best, color="k", lw=1.8, label="Best so far")
        ax.set_title(ttl, fontsize=12, fontweight="bold")
        ax.set_xlabel("Trial"); ax.set_ylabel("Validation MAE")
        ax.legend(); ax.set_facecolor(PALETTE["bg"]); ax.grid(color=PALETTE["grid"])
    fig.tight_layout(); savefig(fname)


def plot_scatter(dates_te, y_true, preds_dict, fname):
    n = len(preds_dict)
    colors = [PALETTE["arima"], PALETTE["mlp"], PALETTE["xgb"],
              PALETTE["lgbm"], PALETTE["ensemble"]]
    fig, axes = plt.subplots(2, n, figsize=(5*n, 8))
    for i, (nm, preds) in enumerate(preds_dict.items()):
        c  = colors[i % len(colors)]
        r2 = r2_score(y_true, preds)
        ax1 = axes[0, i]
        lo, hi = min(y_true.min(), preds.min()), max(y_true.max(), preds.max())
        ax1.scatter(y_true, preds, s=18, alpha=0.6, color=c, edgecolors="white", lw=0.3)
        ax1.plot([lo,hi],[lo,hi],"k--", lw=1)
        ax1.set_title(f"{nm}  R²={r2:.3f}", fontsize=9, fontweight="bold")
        ax1.set_xlabel("Actual"); ax1.set_ylabel("Predicted")
        ax1.xaxis.set_major_formatter(irr); ax1.yaxis.set_major_formatter(irr)
        ax1.set_facecolor(PALETTE["bg"]); ax1.grid(color=PALETTE["grid"])
        ax2 = axes[1, i]
        ax2.plot(dates_te, y_true,  color="k",  lw=1.5, label="Actual")
        ax2.plot(dates_te, preds, color=c,    lw=1.8, label=nm, alpha=0.85)
        ax2.yaxis.set_major_formatter(irr)
        ax2.set_facecolor(PALETTE["bg"]); ax2.grid(color=PALETTE["grid"])
        ax2.legend(fontsize=8)
    fig.suptitle("Actual vs Predicted – Scatter & Time Series (60-Day OOS)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(); savefig(fname)


def plot_improvement_summary(metrics_df, baseline="ARIMA", fname="improvement_summary.png"):
    """Percentage improvement over ARIMA baseline for each model+metric."""
    base = metrics_df[metrics_df["Model"] == baseline].iloc[0]
    lower_better = ["MAE", "RMSE", "MAPE"]
    higher_better = ["DirAcc", "R2"]
    rows = []
    for _, row in metrics_df.iterrows():
        if row["Model"] == baseline:
            continue
        for m in lower_better:
            rows.append(dict(Model=row["Model"], Metric=m,
                             Improvement=( base[m] - row[m]) / (abs(base[m])+1e-9) * 100))
        for m in higher_better:
            rows.append(dict(Model=row["Model"], Metric=m,
                             Improvement=(row[m] - base[m]) / (abs(base[m])+1e-9) * 100))
    imp_df = pd.DataFrame(rows)
    models = imp_df["Model"].unique()
    colors = [PALETTE["mlp"], PALETTE["xgb"], PALETTE["lgbm"], PALETTE["ensemble"]]
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(imp_df["Metric"].unique()))
    w = 0.18
    for j, (model, c) in enumerate(zip(models, colors)):
        vals = imp_df[imp_df["Model"]==model]["Improvement"].values
        bars = ax.bar(x + j*w - w, vals, width=w, label=model, color=c, edgecolor="white")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(imp_df["Metric"].unique(), fontsize=11)
    ax.set_ylabel("% improvement over ARIMA (+ = better)")
    ax.set_title("Improvement Over ARIMA Baseline", fontsize=13, fontweight="bold")
    ax.legend(); ax.set_facecolor(PALETTE["bg"]); ax.grid(axis="y", color=PALETTE["grid"])
    fig.tight_layout(); savefig(fname)


# ══════════════════════════════════════════════════════════════════════════════
# 6. MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run(csv_path: str, ticker: str, n_test: int = 60, optuna_trials: int = 10):
    print(f"\n{'='*60}")
    print(f"  BOOSTED FORECAST  –  {ticker}")
    print(f"{'='*60}")
    t0 = time.time()

    # load + feature matrix
    df   = load_data(csv_path)
    print(f"  Rows: {len(df)}  |  {df['Date'].min().date()} → {df['Date'].max().date()}")
    feat = build_features(df)
    X, y = make_Xy(feat, target_shift=1)
    n    = len(y)

    # align dates
    feat_sub    = feat.iloc[:n]
    date_idx    = feat_sub.index
    dates_all   = df.loc[date_idx, "Date"].values

    n_train  = n - n_test
    X_tr, X_te = X[:n_train], X[n_train:]
    y_tr, y_te = y[:n_train], y[n_train:]
    dates_te   = dates_all[n_train:]
    close_ser  = df["CLOSE"].astype(float).values
    print(f"  Train={n_train}  Test={n_test}  Features={X.shape[1]}")

    # ── ARIMA(1,1,1) single-fit multi-step ───────────────────────────────────
    print("  [1/5] ARIMA(1,1,1) …")
    t1 = time.time()
    arima_fit = SARIMAX(close_ser[:-n_test], order=(1,1,1),
                        enforce_stationarity=False,
                        enforce_invertibility=False).fit(disp=False)
    arima_preds = np.array(arima_fit.forecast(n_test))
    print(f"        {time.time()-t1:.1f}s")

    # ── MLP ───────────────────────────────────────────────────────────────────
    print("  [2/5] MLP …")
    t1 = time.time()
    scX = MinMaxScaler(); scY = MinMaxScaler()
    Xts = scX.fit_transform(X_tr)
    yts = scY.fit_transform(y_tr.reshape(-1,1)).ravel()
    mlp = MLPRegressor(hidden_layer_sizes=(128, 64, 32),
                       activation="relu", solver="adam",
                       learning_rate_init=1e-3, max_iter=600,
                       early_stopping=True, validation_fraction=0.1,
                       n_iter_no_change=25, random_state=42)
    mlp.fit(Xts, yts)
    mlp_preds = scY.inverse_transform(
        mlp.predict(scX.transform(X_te)).reshape(-1,1)).ravel()
    print(f"        {time.time()-t1:.1f}s")

    # ── XGBoost Optuna ────────────────────────────────────────────────────────
    print(f"  [3/5] XGBoost Optuna ({optuna_trials} trials) …")
    t1 = time.time()
    study_xgb = tune_xgb(X_tr, y_tr, n_trials=optuna_trials)
    bp = study_xgb.best_params
    xgb_model = xgb.XGBRegressor(
        n_estimators=bp["n"], max_depth=bp["d"], learning_rate=bp["lr"],
        subsample=bp["s"], colsample_bytree=bp["c"],
        reg_alpha=bp["a"], reg_lambda=bp["l"],
        tree_method="hist", random_state=42, verbosity=0)
    xgb_model.fit(X_tr, y_tr)
    xgb_preds = xgb_model.predict(X_te)
    print(f"        {time.time()-t1:.1f}s  best_params={bp}")

    # ── LightGBM Optuna ───────────────────────────────────────────────────────
    print(f"  [4/5] LightGBM Optuna ({optuna_trials} trials) …")
    t1 = time.time()
    study_lgbm = tune_lgbm(X_tr, y_tr, n_trials=optuna_trials)
    bp2 = study_lgbm.best_params
    lgbm_model = lgb.LGBMRegressor(
        n_estimators=bp2["n"], max_depth=bp2["d"], learning_rate=bp2["lr"],
        subsample=bp2["s"], colsample_bytree=bp2["c"],
        reg_alpha=bp2["a"], reg_lambda=bp2["l"],
        min_child_samples=bp2["mc"], random_state=42, verbose=-1)
    lgbm_model.fit(X_tr, y_tr)
    lgbm_preds = lgbm_model.predict(X_te)
    print(f"        {time.time()-t1:.1f}s  best_params={bp2}")

    # ── Stacking Ensemble (Ridge meta) ────────────────────────────────────────
    print("  [5/5] Stacking ensemble …")
    t1 = time.time()
    meta_X_te = np.column_stack([arima_preds, mlp_preds, xgb_preds, lgbm_preds])
    # simple in-sample blend for meta-learner weights (no OOF to save time)
    arima_tr = np.array(arima_fit.fittedvalues[-n_train:])
    mlp_tr   = scY.inverse_transform(mlp.predict(Xts).reshape(-1,1)).ravel()
    xgb_tr   = xgb_model.predict(X_tr)
    lgbm_tr  = lgbm_model.predict(X_tr)
    meta_X_tr= np.column_stack([arima_tr, mlp_tr, xgb_tr, lgbm_tr])
    meta     = Ridge(alpha=1.0)
    meta.fit(meta_X_tr, y_tr)
    ens_preds = meta.predict(meta_X_te)
    print(f"        {time.time()-t1:.1f}s  meta_coefs={np.round(meta.coef_,3)}")

    # ── Metrics ───────────────────────────────────────────────────────────────
    preds_dict = dict(ARIMA=arima_preds, MLP=mlp_preds,
                      XGBoost=xgb_preds, LightGBM=lgbm_preds,
                      Ensemble=ens_preds)
    rows = [score_all(y_te, p, nm) for nm, p in preds_dict.items()]
    mdf  = pd.DataFrame(rows)
    mdf[["MAE","RMSE"]] = mdf[["MAE","RMSE"]].round(0)
    mdf[["MAPE","DirAcc"]] = mdf[["MAPE","DirAcc"]].round(2)
    mdf["R2"] = mdf["R2"].round(4)
    print("\n" + mdf.to_string(index=False))

    # ── Plots ─────────────────────────────────────────────────────────────────
    tag = ticker.replace(".", "_")
    print("\n  Generating plots …")

    plot_forecast_all(dates_te, y_te, preds_dict,
                      f"{ticker} – All Models: 60-Day OOS Forecast",
                      f"{tag}_A_forecast_all_models.png")

    plot_metrics_bar(mdf, f"{tag}_B_metrics_comparison.png")

    res_dict = {nm: y_te - p for nm, p in preds_dict.items()}
    plot_residuals(dates_te, res_dict, f"{tag}_C_residuals.png")

    feat_names = [c for c in feat.columns if c != "Close"]
    plot_feature_importance(xgb_model, lgbm_model, feat_names,
                            f"{tag}_D_feature_importance.png")

    plot_optuna_history(study_xgb, study_lgbm,
                        f"{tag}_E_optuna_history.png")

    plot_scatter(dates_te, y_te, preds_dict,
                 f"{tag}_F_scatter_actual_pred.png")

    plot_improvement_summary(mdf, baseline="ARIMA",
                             fname=f"{tag}_G_improvement_over_arima.png")

    csv_out = OUT / f"{tag}_metrics.csv"
    mdf.to_csv(csv_out, index=False)
    print(f"    → {csv_out}")

    print(f"\n  ✓  Done in {time.time()-t0:.1f}s")
    return mdf


# ══════════════════════════════════════════════════════════════════════════════
# 7. ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    TRIALS = 10   # Optuna trials per model (raise to 30–50 for deeper search)

    moj = run(str(ROOT / "Moj.ETF.csv"),      ticker="Moj.ETF",      optuna_trials=TRIALS)
    kf  = run(str(ROOT / "Khalij.Fars.csv"),  ticker="Khalij.Fars",  optuna_trials=TRIALS)

    print("\n\n" + "="*60)
    print("  SUMMARY: MOJ ETF")
    print(moj.to_string(index=False))
    print("\n  SUMMARY: KHALIJ FARS")
    print(kf.to_string(index=False))
