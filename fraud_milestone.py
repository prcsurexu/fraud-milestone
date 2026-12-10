"""
Milestone pipeline: accounting-fraud detection baselines vs. ML on Bao et al. (2020) data.

Usage:
    python fraud_milestone.py --data data_FraudDetection_JAR2020.csv --out results

Data: https://github.com/JarFraud/FraudDetection  (data_FraudDetection_JAR2020.csv)
Outputs (in --out):
    data_summary.txt        sample sizes, fraud rates, Beneish coverage
    results.csv             AUC [95% bootstrap CI], Precision/Recall@Top1% per split x model
    results_table.tex       same table, ready to \\input{} in the NeurIPS report
    size_subgroups.csv      HC-3 start: AUC by firm-size tercile on the SOX test set
    confusion_matrices.txt  confusion matrices (top-1% cut; Beneish also at M > -1.78)
    fig_auc.png             AUC with 95% CI by model and split
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAW28 = ["act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt",
         "dp", "ib", "invt", "ivao", "ivst", "lct", "lt", "ni", "ppegt", "pstk",
         "re", "rect", "sale", "sstk", "txp", "txt", "xint", "prcc_f"]
DECHOW_RATIOS = ["dch_wc", "ch_rsst", "dch_rec", "dch_inv", "soft_assets", "ch_cs",
                 "ch_cm", "ch_roa", "issue", "bm", "dpi", "reoa", "ebit", "ch_fcf"]
LABEL, YEAR, FIRM, AAER_ID = "misstate", "fyear", "gvkey", "p_aaer"
SEED = 42
N_BOOT = 500


# ---------------------------------------------------------------- data
def load(path):
    if not os.path.exists(path):
        folder = os.path.dirname(os.path.abspath(path))
        csvs = [f for f in os.listdir(folder) if f.lower().endswith(".csv")]
        raise SystemExit(f"Data file not found: {path}\nCSV files in {folder}: {csvs or 'none'}\n"
                         "Put data_FraudDetection_JAR2020.csv in the same folder as this script, "
                         "or run: python fraud_milestone.py --data <path to csv>")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    for c in [LABEL, YEAR, FIRM]:
        if c not in df.columns:
            raise SystemExit(f"Required column '{c}' not found. Columns: {list(df.columns)[:50]}")
    missing = [c for c in RAW28 if c not in df.columns]
    if missing:
        print(f"[warn] raw variables not found, skipped: {missing}")
    df[LABEL] = (df[LABEL] > 0).astype(int)
    df = df.sort_values([FIRM, YEAR]).reset_index(drop=True)
    return df


def safe_div(a, b):
    out = a / b.replace(0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def add_beneish(df):
    """Beneish (1999) 8-variable M-score. SG&A (xsga) is not in the Bao data, so SGAI is
    fixed at its neutral value 1; gross PPE (ppegt) proxies net PPE in AQI and DEPI."""
    g = df.groupby(FIRM)
    lag = {c: g[c].shift(1) for c in ["rect", "sale", "cogs", "act", "ppegt", "at", "dp",
                                       "lct", "dltt", "che", "dlc", "txp"] if c in df}
    consecutive = (df[YEAR] - g[YEAR].shift(1)) == 1
    for c in lag:
        lag[c] = lag[c].where(consecutive)

    gm, gm_l = safe_div(df.sale - df.cogs, df.sale), safe_div(lag["sale"] - lag["cogs"], lag["sale"])
    aq, aq_l = 1 - safe_div(df.act + df.ppegt, df["at"]), 1 - safe_div(lag["act"] + lag["ppegt"], lag["at"])
    dep, dep_l = safe_div(df.dp, df.dp + df.ppegt), safe_div(lag["dp"], lag["dp"] + lag["ppegt"])
    lev, lev_l = safe_div(df.lct + df.dltt, df["at"]), safe_div(lag["lct"] + lag["dltt"], lag["at"])

    comp = pd.DataFrame(index=df.index)
    comp["DSRI"] = safe_div(safe_div(df.rect, df.sale), safe_div(lag["rect"], lag["sale"]))
    comp["GMI"] = safe_div(gm_l, gm)
    comp["AQI"] = safe_div(aq, aq_l)
    comp["SGI"] = safe_div(df.sale, lag["sale"])
    comp["DEPI"] = safe_div(dep_l, dep)
    comp["SGAI"] = 1.0
    comp["LVGI"] = safe_div(lev, lev_l)
    comp["TATA"] = safe_div((df.act - lag["act"]) - (df.che - lag["che"])
                            - (df.lct - lag["lct"]) + (df.dlc - lag["dlc"])
                            + (df.txp - lag["txp"]) - df.dp, df["at"])
    return comp


def beneish_score(comp, train_idx):
    """Winsorize components at train-set 1/99 pct, fill missing with neutral values, apply formula."""
    c = comp.copy()
    neutral = {"DSRI": 1, "GMI": 1, "AQI": 1, "SGI": 1, "DEPI": 1, "SGAI": 1, "LVGI": 1, "TATA": 0}
    for k in neutral:
        lo, hi = c.loc[train_idx, k].quantile([0.01, 0.99])
        c[k] = c[k].clip(lo, hi).fillna(neutral[k])
    m = (-4.84 + 0.920 * c.DSRI + 0.528 * c.GMI + 0.404 * c.AQI + 0.892 * c.SGI
         + 0.115 * c.DEPI - 0.172 * c.SGAI + 4.679 * c.TATA - 0.327 * c.LVGI)
    return m


# ---------------------------------------------------------------- models
def make_models(raw_cols, ratio_cols):
    models = {}
    if ratio_cols:
        models["Dechow-ratio logit"] = (ratio_cols, make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced")))
    models["Logit (28 raw)"] = (raw_cols, make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced")))
    models["Random Forest"] = (raw_cols + ratio_cols, make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                               n_jobs=-1, random_state=SEED)))
    models["Gradient Boosting"] = (raw_cols + ratio_cols, HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=SEED))
    return models


# ---------------------------------------------------------------- metrics
def top_k(y, s, frac=0.01):
    k = max(1, int(np.ceil(frac * len(y))))
    idx = np.argsort(-s)[:k]
    tp = y[idx].sum()
    return tp / k, tp / max(1, y.sum()), k


def boot_auc(y, s, rng):
    vals = []
    n = len(y)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        vals.append(roc_auc_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def evaluate(name, split, y, s, rng, rows, cms, extra_cm=None):
    auc = roc_auc_score(y, s)
    lo, hi = boot_auc(y, s, rng)
    p1, r1, k = top_k(y, s)
    rows.append(dict(split=split, model=name, auc=auc, auc_lo=lo, auc_hi=hi,
                     prec_top1=p1, recall_top1=r1, base_rate=y.mean(), n_test=len(y), n_fraud=int(y.sum())))
    thr = np.sort(s)[-k]
    cm = confusion_matrix(y, (s >= thr).astype(int), labels=[0, 1])
    cms.append(f"[{split}] {name} | flag top 1% (k={k})\n"
               f"           pred=0   pred=1\n  actual=0 {cm[0,0]:8d} {cm[0,1]:8d}\n  actual=1 {cm[1,0]:8d} {cm[1,1]:8d}\n")
    if extra_cm is not None:
        cm2 = confusion_matrix(y, extra_cm.astype(int), labels=[0, 1])
        cms.append(f"[{split}] {name} | flag M > -1.78 (Beneish threshold), flagged={int(extra_cm.sum())}\n"
                   f"           pred=0   pred=1\n  actual=0 {cm2[0,0]:8d} {cm2[0,1]:8d}\n  actual=1 {cm2[1,0]:8d} {cm2[1,1]:8d}\n")


# ---------------------------------------------------------------- main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(here, "data_FraudDetection_JAR2020.csv"),
                    help="defaults to data_FraudDetection_JAR2020.csv next to this script")
    ap.add_argument("--out", default=os.path.join(here, "results"))
    ap.add_argument("--start", type=int, default=1991, help="first fiscal year used")
    ap.add_argument("--pre_end", type=int, default=2000, help="last pre-SOX training year")
    ap.add_argument("--post_start", type=int, default=2003, help="first post-SOX test year")
    ap.add_argument("--post_end", type=int, default=2008, help="last test year (AAER detection lag)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = load(a.data)
    comp = add_beneish(df)
    df = df[(df[YEAR] >= a.start) & (df[YEAR] <= a.post_end)]
    comp = comp.loc[df.index]
    raw_cols = [c for c in RAW28 if c in df.columns]
    ratio_cols = [c for c in DECHOW_RATIOS if c in df.columns]
    models = make_models(raw_cols, ratio_cols)

    # ---- splits
    splits = {}
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr, te = next(gss.split(df, groups=df[FIRM]))
    splits["Random (firm-grouped)"] = (df.index[tr], df.index[te])

    pre = df[df[YEAR] <= a.pre_end]
    post = df[(df[YEAR] >= a.post_start)]
    if AAER_ID in df.columns:  # serial frauds spanning both periods: drop their training years
        span = set(post.loc[post[LABEL] == 1, AAER_ID].dropna()) - {0}
        pre = pre[~((pre[LABEL] == 1) & pre[AAER_ID].isin(span))]
    splits["SOX out-of-time"] = (pre.index, post.index)

    # ---- data summary
    lines = [f"Years used: {df[YEAR].min()}-{df[YEAR].max()}  firm-years={len(df)}  firms={df[FIRM].nunique()}",
             f"Fraud firm-years={int(df[LABEL].sum())}  fraud rate={df[LABEL].mean():.4%}",
             f"Raw vars used ({len(raw_cols)}): {raw_cols}",
             f"Ratio vars used ({len(ratio_cols)}): {ratio_cols}",
             "Beneish component coverage (non-missing share): " +
             ", ".join(f"{k}={comp[k].notna().mean():.0%}" for k in comp.columns if k != "SGAI")]
    for sname, (tri, tei) in splits.items():
        lines.append(f"[{sname}] train n={len(tri)} fraud={int(df.loc[tri, LABEL].sum())} "
                     f"({df.loc[tri, LABEL].mean():.3%}) | test n={len(tei)} fraud={int(df.loc[tei, LABEL].sum())} "
                     f"({df.loc[tei, LABEL].mean():.3%})")
    lines.append("Fraud firm-years by year:\n" + df.groupby(YEAR)[LABEL].agg(["size", "sum"]).to_string())
    open(os.path.join(a.out, "data_summary.txt"), "w").write("\n".join(lines))
    print("\n".join(lines[:6 + len(splits)]))

    # ---- run
    rows, cms, size_rows = [], [], []
    for sname, (tri, tei) in splits.items():
        y_tr, y_te = df.loc[tri, LABEL].values, df.loc[tei, LABEL].values
        m = beneish_score(comp, tri).loc[tei].values
        evaluate("Beneish M-score (fixed)", sname, y_te, m, rng, rows, cms, extra_cm=(m > -1.78))
        scores = {"Beneish M-score (fixed)": m}
        for mname, (cols, model) in models.items():
            model.fit(df.loc[tri, cols], y_tr)
            s = model.predict_proba(df.loc[tei, cols])[:, 1]
            evaluate(mname, sname, y_te, s, rng, rows, cms)
            scores[mname] = s
            print(f"  done: {sname} / {mname}")
        if sname == "SOX out-of-time":  # HC-3 start: firm-size terciles by total assets
            size = df.loc[tei, "at"]
            terc = pd.qcut(size.rank(method="first"), 3, labels=["Small", "Mid", "Large"]).values
            for mname, s in scores.items():
                for t in ["Small", "Mid", "Large"]:
                    msk = terc == t
                    yy, ss = y_te[msk], s[msk]
                    if yy.sum() >= 5 and yy.sum() < len(yy):
                        lo, hi = boot_auc(yy, ss, rng)
                        size_rows.append(dict(model=mname, size=t, n=int(msk.sum()), n_fraud=int(yy.sum()),
                                              auc=roc_auc_score(yy, ss), auc_lo=lo, auc_hi=hi))

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "results.csv"), index=False)
    pd.DataFrame(size_rows).to_csv(os.path.join(a.out, "size_subgroups.csv"), index=False)
    open(os.path.join(a.out, "confusion_matrices.txt"), "w").write("\n".join(cms))

    # ---- LaTeX table
    tex = ["\\begin{table}[t]", "\\centering", "\\small",
           "\\caption{Test-set performance. AUC with 95\\% bootstrap CI (" + str(N_BOOT) +
           " resamples); P@1\\% and R@1\\% = precision and recall among the top 1\\% highest-scored firm-years.}",
           "\\label{tab:results}", "\\begin{tabular}{llccc}", "\\toprule",
           "Split & Model & AUC [95\\% CI] & P@1\\% & R@1\\% \\\\", "\\midrule"]
    for sname, g in res.groupby("split", sort=False):
        first = True
        for _, r in g.iterrows():
            tex.append(f"{sname if first else ''} & {r.model} & {r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}] "
                       f"& {r.prec_top1:.3f} & {r.recall_top1:.3f} \\\\")
            first = False
        tex.append(f" & \\textit{{base rate}} & & {g.base_rate.iloc[0]:.4f} & \\\\")
        tex.append("\\midrule")
    tex[-1] = "\\bottomrule"
    tex += ["\\end{tabular}", "\\end{table}"]
    open(os.path.join(a.out, "results_table.tex"), "w").write("\n".join(tex))

    # ---- figure
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    model_names = list(res.model.unique())
    split_names = list(res.split.unique())
    w = 0.8 / len(split_names)
    colors = ["#4C72B0", "#DD8452"]
    for j, sname in enumerate(split_names):
        g = res[res.split == sname].set_index("model").reindex(model_names)
        x = np.arange(len(model_names)) + (j - (len(split_names) - 1) / 2) * w
        ax.errorbar(x, g.auc, yerr=[g.auc - g.auc_lo, g.auc_hi - g.auc], fmt="o",
                    color=colors[j % 2], capsize=3, label=sname)
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_xticks(np.arange(len(model_names)))
    ax.set_xticklabels([m.replace(" (", "\n(") for m in model_names], fontsize=7)
    ax.set_ylabel("Test AUC (95% CI)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_auc.png"), dpi=300)

    print("\n" + res[["split", "model", "auc", "auc_lo", "auc_hi", "prec_top1", "recall_top1"]]
          .round(3).to_string(index=False))
    print(f"\nAll outputs written to: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
