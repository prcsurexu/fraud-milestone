"""
Final-report extension: do 10-K text features add fraud signal beyond financial statements,
especially after SOX?  Also runs the placebo-break test and a tech vs non-tech breakdown.

Put these three files next to this script (or pass paths):
  1. data_FraudDetection_JAR2020.csv            Bao et al. (2020), github.com/JarFraud/FraudDetection
  2. gvkey_ciks.csv                             from R:  install.packages("farr"); library(farr)
                                                         write.csv(gvkey_ciks, "gvkey_ciks.csv", row.names = FALSE)
  3. Loughran-McDonald_10X_Summaries_1993-2025.csv   sraf.nd.edu/sec-edgar-data/lm_10x_summaries/
Run:  python nlp_extension.py
Outputs go to results_nlp/ next to the script.
Text features are percentile ranks within each fiscal year (era-adjusted).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata

RAW28 = ["act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt", "dp", "ib", "invt", "ivao",
         "ivst", "lct", "lt", "ni", "ppegt", "pstk", "re", "rect", "sale", "sstk", "txp", "txt", "xint", "prcc_f"]
RATIOS = ["dch_wc", "ch_rsst", "dch_rec", "dch_inv", "soft_assets", "ch_cs", "ch_cm", "ch_roa", "issue", "bm",
          "dpi", "reoa", "ebit", "ch_fcf"]
LABEL, YEAR, FIRM, AAER = "misstate", "fyear", "gvkey", "p_aaer"
SEED, N_BOOT = 42, 500
TENK = {"10-K", "10-K405", "10-KSB", "10-KSB40", "10-KT", "10-K405T", "10-KT405"}


# ------------------------------------------------------------------------------------------ loading
def need(path):
    if not os.path.exists(path):
        raise SystemExit(f"Missing file: {path}\nSee the header of this script for where to get it.")
    return path


def load_bao(path):
    df = pd.read_csv(need(path))
    df.columns = [c.strip().lower() for c in df.columns]
    df[LABEL] = (df[LABEL] > 0).astype(int)
    df[FIRM] = pd.to_numeric(df[FIRM], errors="coerce").astype("Int64")
    return df


def load_link(path):
    lk = pd.read_csv(need(path), dtype=str)
    lk.columns = [c.strip().lower() for c in lk.columns]
    lk[FIRM] = pd.to_numeric(lk["gvkey"], errors="coerce").astype("Int64")
    lk["cik"] = pd.to_numeric(lk["cik"], errors="coerce").astype("Int64")
    for c in ("first_date", "last_date"):
        lk[c] = pd.to_datetime(lk[c], errors="coerce") if c in lk else pd.NaT
    return lk.dropna(subset=[FIRM, "cik"])


def find(cols, key, exclude=None):
    for c in cols:
        lc = c.lower()
        if key in lc and not (exclude and exclude in lc):
            return c
    return None


def load_lm(path):
    with open(need(path), encoding="utf-8", errors="ignore") as fh:
        first = fh.readline()
    sep = "\t" if first.count("\t") > first.count(",") else ","  # works for the CSV or a tab-separated copy
    head = pd.read_csv(path, nrows=5, sep=sep)
    cols = list(head.columns)
    m = {"cik": find(cols, "cik"), "fdate": find(cols, "filing_date"), "cpr": find(cols, "cpr"),
         "form": find(cols, "form"), "sic": next((c for c in cols if c.lower() == "sic"), None),
         "words": next((c for c in cols if c.lower() == "n_words"), None), "unique": find(cols, "unique"),
         "neg": find(cols, "negative"), "pos": find(cols, "positive"), "unc": find(cols, "uncertain"),
         "lit": find(cols, "litig"), "strong": find(cols, "strong"), "weak": find(cols, "weak"),
         "constr": find(cols, "constrain"), "negation": find(cols, "negation"), "complex": find(cols, "complex"),
         "netsize": find(cols, "netfilesize"), "exhibits": find(cols, "exhibit")}
    print("LM column mapping:", {k: v for k, v in m.items()})
    missing = [k for k in ("cik", "fdate", "form", "words", "neg", "pos", "unc") if m[k] is None]
    if missing:
        raise SystemExit(f"Could not find LM columns for {missing}. Columns are: {cols}")
    lm = pd.read_csv(path, sep=sep, usecols=[v for v in m.values() if v], low_memory=False)
    lm = lm.rename(columns={v: k for k, v in m.items() if v})
    lm["form"] = lm["form"].astype(str).str.strip().str.upper()
    lm = lm[lm["form"].isin(TENK)].copy()
    lm["cik"] = pd.to_numeric(lm["cik"], errors="coerce").astype("Int64")
    fdate = pd.to_datetime(lm["fdate"].astype(str).str[:8], format="%Y%m%d", errors="coerce")
    per = pd.to_datetime(lm["cpr"].astype(str).str[:8], format="%Y%m%d", errors="coerce") if "cpr" in lm else None
    per = per.where(per.notna(), fdate - pd.Timedelta(days=90)) if per is not None else fdate - pd.Timedelta(days=90)
    lm[YEAR] = np.where(per.dt.month >= 6, per.dt.year, per.dt.year - 1)  # Compustat fiscal-year rule
    lm["fdate"] = fdate
    lm = lm.dropna(subset=["cik", YEAR]).sort_values(["cik", YEAR, "fdate"])
    lm = lm.drop_duplicates(["cik", YEAR], keep="first")  # original filing for that fiscal year
    lm = lm[pd.to_numeric(lm["words"], errors="coerce") > 0]
    return lm


def text_features(lm):
    w = lm["words"].astype(float)
    f = pd.DataFrame({"cik": lm["cik"], YEAR: lm[YEAR].astype(int)})
    if "sic" in lm:
        f["sic"] = pd.to_numeric(lm["sic"], errors="coerce")
    for k in ("neg", "pos", "unc", "lit", "strong", "weak", "constr"):
        if k in lm:
            f[f"tx_{k}"] = lm[k].astype(float) / w
    if "negation" in lm:
        f["tx_net_tone"] = (lm["pos"] - lm["negation"] - lm["neg"]).astype(float) / w
    f["tx_log_words"] = np.log(w)
    if "unique" in lm:
        f["tx_lex_div"] = lm["unique"].astype(float) / w
    if "complex" in lm:
        f["tx_complex"] = lm["complex"].astype(float) / w
    if "netsize" in lm:
        f["tx_log_size"] = np.log1p(lm["netsize"].astype(float))
    if "exhibits" in lm:
        f["tx_exhibits"] = lm["exhibits"].astype(float)
    base = [c for c in f.columns if c.startswith("tx_") and c not in ("tx_exhibits", "tx_log_size")]
    f = f.sort_values(["cik", YEAR])
    g = f.groupby("cik")
    consec = (f[YEAR] - g[YEAR].shift(1)) == 1
    for c in base:  # year-over-year change: how much the report's language moved
        f[c.replace("tx_", "txd_")] = (f[c] - g[c].shift(1)).where(consec)
    # 10-Ks got longer and more cautious for everyone over time (e.g. risk-factor section required from 2005),
    # so raw levels drift across eras. Replace every text feature by its percentile among all 10-Ks of the same
    # fiscal year: "more uncertain than peers this year" transfers across eras better than a raw ratio.
    for c in [c for c in f.columns if c.startswith(("tx_", "txd_"))]:
        f[c] = f.groupby(YEAR)[c].rank(pct=True)
    return f


def merge_text(df, link, tf):
    x = df[[FIRM, YEAR]].reset_index().merge(link[[FIRM, "cik", "first_date", "last_date"]], on=FIRM, how="left")
    lo = pd.to_datetime(x[YEAR].astype(int).astype(str) + "-01-01")
    hi = pd.to_datetime((x[YEAR].astype(int) + 1).astype(str) + "-12-31")
    ok = (x["first_date"].isna() | (x["first_date"] <= hi)) & (x["last_date"].isna() | (x["last_date"] >= lo))
    x = x[ok & x["cik"].notna()].sort_values(["index", "first_date"], ascending=[True, False])
    x = x.drop_duplicates("index")[["index", "cik"]]
    out = df.reset_index().merge(x, on="index", how="left")
    out = out.merge(tf, on=["cik", YEAR], how="left").set_index("index")
    return out


# ------------------------------------------------------------------------------------------ evaluation
def boot_idx(n, rng):
    return [rng.integers(0, n, n) for _ in range(N_BOOT)]


def auc_ci(y, s, idx):
    v = [roc_auc_score(y[i], s[i]) for i in idx if 0 < y[i].sum() < len(i)]
    return np.percentile(v, [2.5, 97.5])


def paired_delta(y, s_new, s_old, idx):
    d = [roc_auc_score(y[i], s_new[i]) - roc_auc_score(y[i], s_old[i]) for i in idx if 0 < y[i].sum() < len(i)]
    return np.mean(d), *np.percentile(d, [2.5, 97.5]), np.mean(np.array(d) <= 0)


def top1(y, s):
    k = max(1, int(np.ceil(0.01 * len(y))))
    return int(y[np.argsort(-s)[:k]].sum()), k


def logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced"))


def gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                          random_state=SEED)


def splits_for(d, pre=(1993, 2000), post=(2003, 2008)):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr, te = next(gss.split(d, groups=d[FIRM]))
    out = {"Random (firm-grouped)": (d.index[tr], d.index[te])}
    a = d[(d[YEAR] >= pre[0]) & (d[YEAR] <= pre[1])]
    b = d[(d[YEAR] >= post[0]) & (d[YEAR] <= post[1])]
    if AAER in d:
        span = set(b.loc[b[LABEL] == 1, AAER].dropna()) - {0}
        a = a[~((a[LABEL] == 1) & a[AAER].isin(span))]
    out["SOX out-of-time"] = (a.index, b.index)
    return out


# ------------------------------------------------------------------------------------------ main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--bao", default=os.path.join(here, "data_FraudDetection_JAR2020.csv"))
    ap.add_argument("--link", default=os.path.join(here, "gvkey_ciks.csv"))
    ap.add_argument("--lm", default=os.path.join(here, "Loughran-McDonald_10X_Summaries_1993-2025.csv"))
    ap.add_argument("--out", default=os.path.join(here, "results_nlp"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    log = []

    def say(s):
        print(s); log.append(s)

    bao = load_bao(a.bao)
    bao = bao[(bao[YEAR] >= 1991) & (bao[YEAR] <= 2008)]
    raw = [c for c in RAW28 if c in bao]
    rat = [c for c in RATIOS if c in bao]
    fin = raw + rat

    # ---------------- placebo break (financial only, full sample, no text needed)
    say("\n=== Placebo break: financial models, train 1991-95 vs test 1998-2000 ===")
    pl_rows = []
    d0 = bao[(bao[YEAR] >= 1991) & (bao[YEAR] <= 2000)]
    sp = splits_for(d0, pre=(1991, 1995), post=(1998, 2000))
    for sname, (tr, te) in sp.items():
        y = d0.loc[te, LABEL].values
        idx = boot_idx(len(y), rng)
        for mname, cols, mk in [("Dechow-ratio logit", rat, logit), ("Logit (fin)", fin, logit),
                                ("Gradient boosting (fin)", fin, gbm)]:
            m = mk().fit(d0.loc[tr, cols], d0.loc[tr, LABEL])
            s = m.predict_proba(d0.loc[te, cols])[:, 1]
            lo, hi = auc_ci(y, s, idx)
            pl_rows.append(dict(split=sname.replace("SOX out-of-time", "Placebo out-of-time"), model=mname,
                                auc=roc_auc_score(y, s), auc_lo=lo, auc_hi=hi, n_test=len(y), n_fraud=int(y.sum())))
            say(f"  {pl_rows[-1]['split']:24s} {mname:26s} AUC {pl_rows[-1]['auc']:.3f} [{lo:.3f}, {hi:.3f}]")
    pd.DataFrame(pl_rows).to_csv(os.path.join(a.out, "placebo.csv"), index=False)

    # ---------------- text merge
    say("\n=== Merging 10-K text features ===")
    tf = text_features(load_lm(a.lm))
    txt_cols = [c for c in tf.columns if c.startswith(("tx_", "txd_"))]
    df = merge_text(bao, load_link(a.link), tf)
    has = df["tx_log_words"].notna()
    say(f"Firm-years with a matched 10-K: {has.sum():,} of {len(df):,} ({has.mean():.1%}); "
        f"frauds matched: {int(df.loc[has, LABEL].sum())} of {int(df[LABEL].sum())}")
    cov = df.assign(matched=has).groupby(YEAR).agg(n=(LABEL, "size"), matched=("matched", "mean"),
                                                   frauds=(LABEL, "sum"),
                                                   frauds_matched=(LABEL, lambda s: int(s[has[s.index]].sum())))
    cov.to_csv(os.path.join(a.out, "coverage_by_year.csv"))
    say(cov.round(3).to_string())
    d = df[has & (df[YEAR] >= 1993)].copy()  # all comparisons use the same matched rows

    # ---------------- main comparison
    say("\n=== Financial vs financial + text (same matched rows) ===")
    models = [("Dechow-ratio logit", rat, logit), ("Text only (logit)", txt_cols, logit),
              ("Logit: financial", fin, logit), ("Logit: financial + text", fin + txt_cols, logit),
              ("GBM: financial", fin, gbm), ("GBM: financial + text", fin + txt_cols, gbm)]
    rows, deltas, coefs, ind_rows = [], [], [], []
    for sname, (tr, te) in splits_for(d).items():
        y = d.loc[te, LABEL].values
        idx = boot_idx(len(y), rng)
        sc = {}
        for mname, cols, mk in models:
            m = mk().fit(d.loc[tr, cols], d.loc[tr, LABEL])
            s = m.predict_proba(d.loc[te, cols])[:, 1]
            sc[mname] = s
            lo, hi = auc_ci(y, s, idx)
            hits, k = top1(y, s)
            rows.append(dict(split=sname, model=mname, auc=roc_auc_score(y, s), auc_lo=lo, auc_hi=hi,
                             top1_hits=hits, top1_k=k, n_test=len(y), n_fraud=int(y.sum())))
            say(f"  {sname:22s} {mname:26s} AUC {rows[-1]['auc']:.3f} [{lo:.3f}, {hi:.3f}]  top1% {hits}/{k}")
            if mname == "Logit: financial + text":
                lr = m[-1]
                for c, b in zip(cols, lr.coef_[0]):
                    if c.startswith(("tx_", "txd_")):
                        coefs.append(dict(split=sname, feature=c, std_coef=b))
        # late fusion: average the rank of the financial logit and the text-only logit (two separate opinions)
        ens = "Ensemble: rank average"
        sc[ens] = (rankdata(sc["Logit: financial"]) + rankdata(sc["Text only (logit)"])) / (2 * len(y))
        lo, hi = auc_ci(y, sc[ens], idx)
        hits, k = top1(y, sc[ens])
        rows.append(dict(split=sname, model=ens, auc=roc_auc_score(y, sc[ens]), auc_lo=lo, auc_hi=hi,
                         top1_hits=hits, top1_k=k, n_test=len(y), n_fraud=int(y.sum())))
        say(f"  {sname:22s} {ens:26s} AUC {rows[-1]['auc']:.3f} [{lo:.3f}, {hi:.3f}]  top1% {hits}/{k}")
        for fam, new, old in [("Logit", "Logit: financial + text", "Logit: financial"),
                              ("GBM", "GBM: financial + text", "GBM: financial"),
                              ("Ensemble", ens, "Logit: financial")]:
            mean, lo, hi, p = paired_delta(y, sc[new], sc[old], idx)
            deltas.append(dict(split=sname, comparison=f"{new} vs {old}", delta_auc=mean, lo=lo, hi=hi,
                               share_le_0=p))
            say(f"  {sname:22s} {fam}: text changes AUC by {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        if sname == "SOX out-of-time":
            cmp_models = ("Logit: financial", "Logit: financial + text", ens, "GBM: financial", "GBM: financial + text")
            groups = []
            if "sic" in d:  # tech vs non-tech (SIC from the Loughran-McDonald file)
                sic = d.loc[te, "sic"].values
                tech = ((sic >= 3570) & (sic <= 3579)) | ((sic >= 3660) & (sic <= 3679)) | ((sic >= 7370) & (sic <= 7379))
                groups += [("Tech (SIC 357x, 366x-367x, 737x)", tech), ("Non-tech", ~tech)]
            terc = pd.qcut(d.loc[te, "at"].rank(method="first"), 3, labels=["Small", "Mid", "Large"]).values
            groups += [(f"{t} firms (total assets)", terc == t) for t in ("Small", "Mid", "Large")]
            for grp, msk in groups:
                for mname in cmp_models:
                    yy, ss = y[msk], sc[mname][msk]
                    if 5 <= yy.sum() < len(yy):
                        lo, hi = auc_ci(yy, ss, boot_idx(len(yy), rng))
                        ind_rows.append(dict(group=grp, model=mname, n=int(msk.sum()), n_fraud=int(yy.sum()),
                                             auc=roc_auc_score(yy, ss), auc_lo=lo, auc_hi=hi))

    res = pd.DataFrame(rows); res.to_csv(os.path.join(a.out, "results_nlp.csv"), index=False)
    pd.DataFrame(deltas).to_csv(os.path.join(a.out, "delta_auc.csv"), index=False)
    pd.DataFrame(coefs).sort_values(["split", "std_coef"]).to_csv(os.path.join(a.out, "text_coefficients.csv"), index=False)
    pd.DataFrame(ind_rows).to_csv(os.path.join(a.out, "subgroups_sox.csv"), index=False)
    open(os.path.join(a.out, "log.txt"), "w").write("\n".join(log))

    # ---------------- LaTeX table
    t = ["\\begin{table}[t]", "\\centering", "\\small",
         "\\caption{Financial vs.\\ financial + 10-K text features on the same matched firm-years. AUC with 95\\% "
         "bootstrap CI (" + str(N_BOOT) + " resamples); Top 1\\% = frauds among the top 1\\% of scores.}",
         "\\label{tab:nlp}", "\\begin{tabular}{llcc}", "\\toprule", "Split & Model & AUC [95\\% CI] & Top 1\\% \\\\",
         "\\midrule"]
    for sname, g in res.groupby("split", sort=False):
        for j, (_, r) in enumerate(g.iterrows()):
            t.append(f"{sname if j == 0 else ''} & {r.model} & {r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}] & "
                     f"{r.top1_hits}/{r.top1_k} \\\\")
        t.append("\\midrule")
    t[-1] = "\\bottomrule"
    t += ["\\end{tabular}", "\\end{table}"]
    open(os.path.join(a.out, "results_nlp_table.tex"), "w").write("\n".join(t))

    # ---------------- figure
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    names = [m for m, _, _ in models] + ["Ensemble: rank average"]
    for j, (sname, col) in enumerate([("Random (firm-grouped)", "#2F5D8C"), ("SOX out-of-time", "#D9822B")]):
        g = res[res.split == sname].set_index("model").reindex(names)
        x = np.arange(len(names)) + (j - 0.5) * 0.3
        ax.errorbar(x, g.auc, yerr=[g.auc - g.auc_lo, g.auc_hi - g.auc], fmt="o", color=col, capsize=3, label=sname)
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(": ", ":\n").replace(" (", "\n(") for n in names], fontsize=7)
    ax.set_ylabel("Test AUC (95% CI)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_nlp.png"), dpi=300)
    print(f"\nAll outputs in {a.out}")


if __name__ == "__main__":
    main()
