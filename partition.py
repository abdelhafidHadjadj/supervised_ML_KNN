from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency
from math import log2, sqrt

def stratified_split(df, target_col="Class", test_size=0.2, random_state=0):
    y = df[target_col].astype(str)
    X = df.drop(columns=[target_col])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_tr, X_te, y_tr, y_te




def _jensen_shannon(p, q):
    """JS divergence (0 = identique). p et q sont des vecteurs de probas."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = 0.5*(p+q)
    def _kl(a,b): 
        mask = (a>0) & (b>0)
        return np.sum(a[mask]*np.log2(a[mask]/b[mask]))
    return 0.5*_kl(p,m) + 0.5*_kl(q,m)

def verifier_partitionnement(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    *,
    num_cols: list,
    cat_cols: list,
    id_col: str | None = None,   # si tu as un identifiant unique (ex: patient_id), on l’utilise pour l’overlap
    verbose: bool = True
) -> dict:
    """
    Retourne un rapport dict et imprime un résumé lisible :
    - Distribution des classes (écart absolu, JS divergence)
    - Chevauchement (overlap) entre train/test
    - Représentativité (moyenne/écart-type num; tests KS; chi2 pour cat)
    """
    report = {"classes":{}, "overlap":{}, "representativite":{}}

    # ----- 1) Distribution des classes -----
    dist_tr = y_train.value_counts(normalize=True).sort_index()
    dist_te = y_test.value_counts(normalize=True).sort_index()
    # align
    idx = sorted(set(dist_tr.index) | set(dist_te.index))
    p = dist_tr.reindex(idx, fill_value=0.0).values
    q = dist_te.reindex(idx, fill_value=0.0).values
    abs_diff = np.abs(p-q)
    jsd = _jensen_shannon(p, q)

    report["classes"] = {
        "index": idx,
        "train_proportions": p.tolist(),
        "test_proportions": q.tolist(),
        "abs_diff_per_class": abs_diff.tolist(),
        "max_abs_diff": float(abs_diff.max()),
        "JS_divergence_bits": float(jsd)
    }

    if verbose:
        print("\n📊 Distribution des classes")
        for cls, pt, qt, d in zip(idx, p, q, abs_diff):
            print(f"  - {cls}: train={pt:.3f}, test={qt:.3f}, |Δ|={d:.3f}")
        print(f"  ▶ Max |Δ| = {abs_diff.max():.3f} | JS divergence = {jsd:.4f} bits")

    # ----- 2) Pas de chevauchement -----
    if id_col and (id_col in X_train.columns) and (id_col in X_test.columns):
        overlap_ids = set(X_train[id_col]).intersection(set(X_test[id_col]))
        overlap_rows = len(overlap_ids)
    else:
        # hachage de la ligne complète (features + y) pour détecter des doublons exacts
        def _row_hash(df, y):
            df2 = df.copy()
            df2["__y__"] = y.values
            return pd.util.hash_pandas_object(df2.astype(str), index=False)
        h_tr = set(_row_hash(X_train, y_train).values)
        h_te = set(_row_hash(X_test, y_test).values)
        overlap_rows = len(h_tr.intersection(h_te))

    report["overlap"] = {"overlap_rows": int(overlap_rows)}
    if verbose:
        print("\n🧱 Chevauchement")
        print(f"  ▶ Lignes communes exactes train/test : {overlap_rows}")

    # ----- 3) Représentativité -----
    rep = {"numeriques":{}, "categoriels":{}}

    # 3a) Numériques : moyenne / std + test KS
    for c in num_cols:
        if c not in X_train.columns or c not in X_test.columns: 
            continue
        a = pd.to_numeric(X_train[c], errors="coerce").dropna()
        b = pd.to_numeric(X_test[c], errors="coerce").dropna()
        if len(a)==0 or len(b)==0: 
            continue
        m_tr, s_tr = float(a.mean()), float(a.std(ddof=1))
        m_te, s_te = float(b.mean()), float(b.std(ddof=1))
        rel_diff_mean = abs(m_tr - m_te) / (abs(m_tr) + 1e-9) if abs(m_tr)>1e-9 else abs(m_tr - m_te)
        D, pval = ks_2samp(a, b)

        rep["numeriques"][c] = {
            "train_mean": m_tr, "test_mean": m_te, "rel_diff_mean": rel_diff_mean,
            "train_std": s_tr,  "test_std": s_te,  "rel_diff_std": abs(s_tr - s_te)/(s_tr+1e-9),
            "ks_stat": float(D), "ks_pvalue": float(pval)
        }

    # 3b) Catégorielles : répartition + chi2
    for c in cat_cols:
        if c not in X_train.columns or c not in X_test.columns:
            continue
        ct = pd.crosstab(X_train[c].astype(str), pd.Series(["train"]*len(X_train), index=X_train.index))
        ce = pd.crosstab(X_test[c].astype(str),  pd.Series(["test"]*len(X_test),  index=X_test.index))
        tab = ct.join(ce, how="outer").fillna(0).astype(int)
        if tab.shape[0] > 1:  # au moins 2 modalités
            chi2, pval, dof, _ = chi2_contingency(tab.values)
        else:
            chi2, pval, dof = 0.0, 1.0, 0
        rep["categoriels"][c] = {
            "train_counts": ct["train"].to_dict() if "train" in ct else {},
            "test_counts":  ce["test"].to_dict()  if "test"  in ce else {},
            "chi2": float(chi2), "pvalue": float(pval), "dof": int(dof)
        }

    report["representativite"] = rep

    if verbose:
        print("\n📐 Représentativité")
        # résumé rapide
        # numériques : moyenne KS p<0.05 (suspect)
        ks_bad = [c for c, s in rep["numeriques"].items() if s["ks_pvalue"] < 0.05]
        print(f"  ▶ Numériques avec KS p<0.05 (diff. de distribution possible): {ks_bad if ks_bad else 'aucun'}")
        # catégorielles : p<0.05
        chi_bad = [c for c, s in rep["categoriels"].items() if s["pvalue"] < 0.05]
        print(f"  ▶ Catégorielles avec χ² p<0.05: {chi_bad if chi_bad else 'aucune'}")

    return report
