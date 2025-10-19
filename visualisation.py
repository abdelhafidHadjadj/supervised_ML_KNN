import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.stats import ks_2samp, chi2_contingency
from math import sqrt, pi, exp



# -------------- Helpers -----------------
def _ensure_numeric(df, cols):
    out = {}
    for c in cols:
        if c in df.columns:
            out[c] = pd.to_numeric(df[c], errors="coerce")
    return pd.DataFrame(out, index=df.index)

# -------------- 1) Histograms (numeric) -----------------
def plot_histograms(df, num_cols, bins=30, title_prefix="Histogram"):
    df_num = _ensure_numeric(df, num_cols)
    for col in df_num.columns:
        plt.figure(figsize=(6,4))
        plt.hist(df_num[col].dropna().values, bins=bins)
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.title(f"{title_prefix} — {col}")
        plt.tight_layout()
        plt.show()

# -------------- 2) Boxplots by class (numeric) -------------
def plot_box_by_class(df, num_cols, class_col="Class", title_prefix="Boxplot by class"):
    df_num = _ensure_numeric(df, num_cols)
    y = df[class_col].astype(str)
    classes = y.unique().tolist()
    for col in df_num.columns:
        data = [df_num.loc[y==c, col].dropna().values for c in classes]
        plt.figure(figsize=(6,4))
        plt.boxplot(data, labels=classes, showfliers=True)
        plt.xlabel(class_col)
        plt.ylabel(col)
        plt.title(f"{title_prefix} — {col}")
        plt.tight_layout()
        plt.show()

# -------------- 3) Scatter (two numeric columns) ------------
def plot_scatter(df, x_col, y_col, class_col="Class", title=None):
    x = pd.to_numeric(df[x_col], errors="coerce")
    y = pd.to_numeric(df[y_col], errors="coerce")
    cls = df[class_col].astype(str)
    classes = cls.unique().tolist()

    plt.figure(figsize=(6,5))
    for c in classes:
        mask = (cls == c) & x.notna() & y.notna()
        plt.scatter(x[mask], y[mask], label=c)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(title or f"Scatter: {x_col} vs {y_col}")
    plt.legend()
    plt.tight_layout()
    plt.show()

# -------------- 4) Categorical distribution ----------------
def plot_categorical_counts(df, cat_cols, class_col="Class"):
    for col in cat_cols:
        counts = df[col].astype(str).value_counts(dropna=False)
        plt.figure(figsize=(6,4))
        plt.bar(counts.index.astype(str), counts.values)
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.title(f"Counts — {col}")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

        # By class (stacked proportions)
        ct = pd.crosstab(df[col].astype(str), df[class_col].astype(str)).sort_index()
        props = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

        plt.figure(figsize=(7,5))
        bottom = np.zeros(len(props))
        for c in props.columns:
            plt.bar(props.index, props[c].values, bottom=bottom, label=str(c))
            bottom += props[c].values
        plt.xlabel(col)
        plt.ylabel("Proportion")
        plt.title(f"{col} — Class proportions")
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()
        plt.show()

# -------------- 5) Correlation heatmap (numeric only) ------
def plot_corr_heatmap(df, num_cols, title="Correlation (Pearson)"):
    df_num = _ensure_numeric(df, num_cols)
    C = df_num.corr(method="pearson")  # affine-invariant scaling
    plt.figure(figsize=(max(6, 0.6*len(C.columns)+3), max(5, 0.6*len(C.columns)+2)))
    plt.imshow(C.values, aspect="auto")
    plt.colorbar()
    plt.xticks(ticks=np.arange(len(C.columns)), labels=C.columns, rotation=60)
    plt.yticks(ticks=np.arange(len(C.index)), labels=C.index)
    plt.title(title)
    plt.tight_layout()
    plt.show()

# -------------- 6) PCA 2D (numeric only; raw or normalized) -
def plot_pca_2d(df, num_cols, class_col="Class", title="PCA (2D) on numeric"):
    df_num = _ensure_numeric(df, num_cols).dropna(axis=0, how="any")
    if df_num.empty:
        print("No complete rows in numeric data for PCA.")
        return
    y = df.loc[df_num.index, class_col].astype(str)

    pca = PCA(n_components=2, random_state=0)
    Z = pca.fit_transform(df_num.values)
    classes = np.unique(y.values)

    plt.figure(figsize=(6,5))
    for c in classes:
        mask = (y.values == c)
        plt.scatter(Z[mask,0], Z[mask,1], label=str(c))
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()



# ---------- 1) Class distribution: train vs test ----------
def plot_class_distribution(y_train: pd.Series, y_test: pd.Series, title="Class distribution (train vs test)"):
    ct = (
        pd.DataFrame({
            "train": y_train.value_counts(normalize=True),
            "test":  y_test.value_counts(normalize=True),
        })
        .fillna(0.0)
        .sort_index()
    )
    idx = np.arange(len(ct))
    w = 0.4

    plt.figure(figsize=(7,5))
    plt.bar(idx - w/2, ct["train"].values, width=w, label="train")
    plt.bar(idx + w/2, ct["test"].values,  width=w, label="test")
    plt.xticks(idx, ct.index.astype(str), rotation=0)
    plt.ylabel("Proportion")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

# ---------- 2) Absolute delta of class proportions ----------
def plot_class_abs_deltas(y_train: pd.Series, y_test: pd.Series, title="Absolute difference of class proportions"):
    p = y_train.value_counts(normalize=True).sort_index()
    q = y_test.value_counts(normalize=True).sort_index()
    classes = sorted(set(p.index) | set(q.index))
    diffs = [abs(p.get(c,0.0) - q.get(c,0.0)) for c in classes]

    plt.figure(figsize=(7,4))
    plt.bar(classes, diffs)
    plt.ylabel("|Δ proportion|")
    plt.title(title)
    plt.tight_layout()
    plt.show()

# ---------- 3) Numeric representativity: means (test vs train) ----------
def plot_numeric_mean_deltas(X_train: pd.DataFrame, X_test: pd.DataFrame, num_cols: list, title="Numeric mean: test vs train"):
    rows = []
    for c in num_cols:
        if c not in X_train.columns or c not in X_test.columns: 
            continue
        a = pd.to_numeric(X_train[c], errors="coerce").dropna()
        b = pd.to_numeric(X_test[c],  errors="coerce").dropna()
        if len(a)==0 or len(b)==0: 
            continue
        rows.append((c, float(a.mean()), float(b.mean())))
    if not rows:
        print("No numeric columns with data.")
        return
    dfm = pd.DataFrame(rows, columns=["col","mean_train","mean_test"])
    dfm["delta_abs"] = (dfm["mean_test"] - dfm["mean_train"]).abs()

    plt.figure(figsize=(max(7, 0.4*len(dfm)+3), 5))
    plt.bar(dfm["col"], dfm["mean_train"], label="train mean")
    plt.bar(dfm["col"], dfm["mean_test"],  alpha=0.6, label="test mean")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Mean (original units)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(max(7, 0.4*len(dfm)+3), 4))
    plt.bar(dfm["col"], dfm["delta_abs"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("|test−train| (mean)")
    plt.title("Absolute mean difference by feature")
    plt.tight_layout()
    plt.show()

# ---------- 4) Numeric representativity: stds (test vs train) ----------
def plot_numeric_std_deltas(X_train: pd.DataFrame, X_test: pd.DataFrame, num_cols: list, title="Numeric std: test vs train"):
    rows = []
    for c in num_cols:
        if c not in X_train.columns or c not in X_test.columns:
            continue
        a = pd.to_numeric(X_train[c], errors="coerce").dropna()
        b = pd.to_numeric(X_test[c],  errors="coerce").dropna()
        if len(a)==0 or len(b)==0:
            continue
        rows.append((c, float(a.std(ddof=1)), float(b.std(ddof=1))))
    if not rows:
        print("No numeric columns with data.")
        return
    dfs = pd.DataFrame(rows, columns=["col","std_train","std_test"])
    dfs["delta_abs"] = (dfs["std_test"] - dfs["std_train"]).abs()

    plt.figure(figsize=(max(7, 0.4*len(dfs)+3), 5))
    plt.bar(dfs["col"], dfs["std_train"], label="train std")
    plt.bar(dfs["col"], dfs["std_test"],  alpha=0.6, label="test std")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Std (original units)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(max(7, 0.4*len(dfs)+3), 4))
    plt.bar(dfs["col"], dfs["delta_abs"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("|test−train| (std)")
    plt.title("Absolute std difference by feature")
    plt.tight_layout()
    plt.show()

# ---------- 5) Numeric KS p-values (higher is better similarity) ----------
def plot_numeric_ks_pvalues(X_train: pd.DataFrame, X_test: pd.DataFrame, num_cols: list, title="KS p-values (train vs test)"):
    rows = []
    for c in num_cols:
        if c not in X_train.columns or c not in X_test.columns:
            continue
        a = pd.to_numeric(X_train[c], errors="coerce").dropna()
        b = pd.to_numeric(X_test[c],  errors="coerce").dropna()
        if len(a)==0 or len(b)==0:
            continue
        D, pval = ks_2samp(a, b)
        rows.append((c, float(pval)))
    if not rows:
        print("No numeric columns with data.")
        return
    dfp = pd.DataFrame(rows, columns=["col","pvalue"]).sort_values("pvalue", ascending=True)

    plt.figure(figsize=(max(7, 0.4*len(dfp)+3), 4))
    plt.bar(dfp["col"], dfp["pvalue"])
    plt.axhline(0.05)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("KS p-value")
    plt.title(title + " (horizontal line at 0.05)")
    plt.tight_layout()
    plt.show()

# ---------- 6) Categorical χ² p-values (higher is better similarity) ----------
def plot_categorical_chi2_pvalues(X_train: pd.DataFrame, X_test: pd.DataFrame, cat_cols: list, title_prefix="χ² p-values (train vs test)"):
    rows = []
    for c in cat_cols:
        if c not in X_train.columns or c not in X_test.columns:
            continue
        ct = pd.crosstab(X_train[c].astype(str), pd.Series(["train"]*len(X_train), index=X_train.index))
        ce = pd.crosstab(X_test[c].astype(str),  pd.Series(["test"]*len(X_test),  index=X_test.index))
        tab = ct.join(ce, how="outer").fillna(0).astype(int)
        if tab.shape[0] <= 1:
            rows.append((c, 1.0))
            continue
        chi2, pval, dof, _ = chi2_contingency(tab.values)
        rows.append((c, float(pval)))

    if not rows:
        print("No categorical columns with data.")
        return

    dfc = pd.DataFrame(rows, columns=["col","pvalue"]).sort_values("pvalue", ascending=True)

    plt.figure(figsize=(max(7, 0.4*len(dfc)+3), 4))
    plt.bar(dfc["col"], dfc["pvalue"])
    plt.axhline(0.05)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("χ² p-value")
    plt.title(title_prefix + " (horizontal line at 0.05)")
    plt.tight_layout()
    plt.show()


def _gaussian_pdf(x, mu, sigma):
    if sigma <= 0:
        return np.zeros_like(x)
    c = 1.0/(sigma*sqrt(2*pi))
    z = (x-mu)/sigma
    return c*np.exp(-0.5*z*z)

def plot_gaussian_bands_train_test(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    col: str,
    bins: int = 30,
    class_label: str | None = None,  # optional for title context
):
    """Overlay train/test hist for one numeric column with shaded ±1σ/±2σ/±3σ
    bands computed from TRAIN. Also prints the % within each band for train & test."""
    # numeric series
    a = pd.to_numeric(X_train[col], errors="coerce").dropna().values
    b = pd.to_numeric(X_test[col],  errors="coerce").dropna().values
    if len(a) == 0 or len(b) == 0:
        print(f"[{col}] Not enough numeric values to plot.")
        return

    mu, sigma = float(np.mean(a)), float(np.std(a, ddof=1))
    # histogram range
    lo = min(np.min(a), np.min(b))
    hi = max(np.max(a), np.max(b))
    span = hi - lo
    lo, hi = lo - 0.05*span, hi + 0.05*span

    # proportions in bands
    def _props(x):
        if sigma <= 0:
            return (np.nan, np.nan, np.nan)
        return (
            np.mean((x >= mu-1*sigma) & (x <= mu+1*sigma)),
            np.mean((x >= mu-2*sigma) & (x <= mu+2*sigma)),
            np.mean((x >= mu-3*sigma) & (x <= mu+3*sigma)),
        )
    p1_tr, p2_tr, p3_tr = _props(a)
    p1_te, p2_te, p3_te = _props(b)

    # figure
    plt.figure(figsize=(8,5))
    # hist overlay (density)
    plt.hist(a, bins=bins, range=(lo,hi), alpha=0.6, density=True, label="train")
    plt.hist(b, bins=bins, range=(lo,hi), alpha=0.4, density=True, label="test")

    # gaussian curve from train stats (for reference)
    xs = np.linspace(lo, hi, 400)
    plt.plot(xs, _gaussian_pdf(xs, mu, sigma), linewidth=2)

    # shaded bands
    for k, alpha in zip((1,2,3), (0.12, 0.08, 0.05)):
        left, right = mu-k*sigma, mu+k*sigma
        X = np.linspace(left, right, 200)
        Y = _gaussian_pdf(X, mu, sigma)
        plt.fill_between(X, 0, Y, alpha=alpha)

    title = f"{col} — train/test with ±1σ/±2σ/±3σ bands"
    if class_label:
        title += f" (target: {class_label})"
    plt.title(title)
    plt.xlabel(col); plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # print band coverage (compare to 68/95/99.7% if Gaussian)
    print(f"[{col}] μ={mu:.3f}, σ={sigma:.3f}")
    print(f"  Train within ±1σ/±2σ/±3σ: {p1_tr*100:.1f}% / {p2_tr*100:.1f}% / {p3_tr*100:.1f}%")
    print(f"  Test  within ±1σ/±2σ/±3σ: {p1_te*100:.1f}% / {p2_te*100:.1f}% / {p3_te*100:.1f}%")
