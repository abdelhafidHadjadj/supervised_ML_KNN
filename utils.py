import os
import math
import numpy as np
import pandas as pd
from collections import Counter

# ---------- Common column filtering (used by CSV & ARFF) ----------
def _prepare_export_df(df: pd.DataFrame,
                       *,
                       target_col: str | None,
                       include_flags: str = "auto",     # "drop" | "auto" | "keep"
                       drop_constant_cols: bool = True) -> pd.DataFrame:
    df_out = df.copy()

    # 1) Handle *_is_missing flags
    flag_cols = [c for c in df_out.columns if c.endswith("_is_missing")]
    if include_flags == "drop":
        df_out.drop(columns=flag_cols, inplace=True, errors="ignore")
    elif include_flags == "auto":
        keep = []
        for c in flag_cols:
            s = pd.to_numeric(df_out[c], errors="coerce")
            if (s == 1).sum() > 0:    # keep only if at least one 1
                keep.append(c)
        drop = [c for c in flag_cols if c not in keep]
        if drop:
            df_out.drop(columns=drop, inplace=True, errors="ignore")
    # "keep" -> nothing to do

    # 2) Optional: drop constant columns (except the target)
    if drop_constant_cols:
        drop_consts = []
        for c in df_out.columns:
            if target_col and c == target_col:
                continue
            uniq = pd.unique(df_out[c].dropna())
            if len(uniq) <= 1:
                drop_consts.append(c)
        if drop_consts:
            df_out.drop(columns=drop_consts, inplace=True, errors="ignore")

    return df_out

# ---------- CSV save ----------
def save_as_csv(df: pd.DataFrame,
                path: str,
                *,
                target_col: str | None = None,
                include_flags: str = "auto",      # "drop" | "auto" | "keep"
                drop_constant_cols: bool = True,
                na_rep: str | None = None,        # e.g. "?" (None => keep NA as empty)
                float_format: str | None = None,  # e.g. "%.6f"
                sep: str = ",",
                encoding: str = "utf-8") -> None:
    """
    Save DataFrame to CSV with the same flag/constant-column controls as ARFF.
    - include_flags: "drop" (remove all flags), "auto" (keep only if at least one 1), "keep"
    - drop_constant_cols: drop single-valued columns (except target)
    - na_rep: represent NA as this string (use "?" to match ARFF missing)
    - float_format: like '%.6f'
    - sep: CSV separator (default ',')
    - encoding: file encoding (default 'utf-8')
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    df_out = _prepare_export_df(
        df, target_col=target_col,
        include_flags=include_flags,
        drop_constant_cols=drop_constant_cols
    )

    df_out.to_csv(
        path, index=False, na_rep=na_rep, float_format=float_format,
        sep=sep, encoding=encoding
    )
    print(f"✅ CSV sauvegardé → {path}")

# ---------- ARFF save (unchanged behavior, shown here for completeness) ----------
def _arff_escape(val: str) -> str:
    if val is None:
        return "?"
    s = str(val).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{s}'"

def _is_binary_numeric(series: pd.Series) -> bool:
    if not pd.api.types.is_numeric_dtype(series):
        return False
    vals = pd.unique(series.dropna())
    return set(map(float, vals)).issubset({0.0, 1.0}) and len(vals) > 0

def _infer_arff_attribute(colname: str,
                          series: pd.Series,
                          *,
                          target_col: str | None = None,
                          nominal_max_card: int = 50) -> tuple[str, str, callable]:
    s = series
    if _is_binary_numeric(s) or pd.api.types.is_bool_dtype(s) or str(s.dtype).lower() in ("bool", "boolean"):
        def fmt01(x):
            if pd.isna(x): return "?"
            return "1" if float(x) == 1.0 or bool(x) else "0"
        return colname, "{0,1}", fmt01
    if pd.api.types.is_numeric_dtype(s):
        def fmt_num(x):
            if pd.isna(x) or (isinstance(x, float) and (math.isinf(x) or math.isnan(x))):
                return "?"
            return str(float(x)) if isinstance(x, (np.floating, float)) else str(x)
        return colname, "NUMERIC", fmt_num

    vals = pd.unique(s.dropna().astype(str))
    card = len(vals)
    make_nominal = (card > 0 and card <= nominal_max_card) or (target_col is not None and colname == target_col)
    if make_nominal:
        freq = Counter(s.dropna().astype(str))
        ordered = [v for v, _ in freq.most_common()]
        levels = ",".join(_arff_escape(v) for v in ordered)
        def fmt_nom(x):
            if pd.isna(x): return "?"
            return _arff_escape(str(x))
        return colname, "{" + levels + "}", fmt_nom
    def fmt_str(x):
        if pd.isna(x): return "?"
        return _arff_escape(str(x))
    return colname, "STRING", fmt_str

def save_as_arff(df: pd.DataFrame,
                 path: str,
                 *,
                 relation: str = "dataset",
                 target_col: str | None = None,
                 nominal_max_card: int = 50,
                 include_flags: str = "auto",   # "keep" | "drop" | "auto"
                 drop_constant_cols: bool = True) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df_out = _prepare_export_df(
        df, target_col=target_col,
        include_flags=include_flags,
        drop_constant_cols=drop_constant_cols
    )
    specs = []
    for col in df_out.columns:
        name, typ, fmt = _infer_arff_attribute(
            col, df_out[col], target_col=target_col, nominal_max_card=nominal_max_card
        )
        specs.append((name, typ, fmt))

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"@RELATION {relation}\n\n")
        for name, typ, _ in specs:
            safe = name
            if any(ch.isspace() for ch in name) or any(ch in "',{}%" for ch in name):
                safe = _arff_escape(name)
            f.write(f"@ATTRIBUTE {safe} {typ}\n")
        f.write("\n@DATA\n")
        for _, row in df_out.iterrows():
            vals_txt = []
            for (name, _typ, fmt) in specs:
                vals_txt.append(fmt(row[name]) if name in row else "?")
            f.write(",".join(vals_txt) + "\n")
    print(f"✅ ARFF sauvegardé → {path}")

# ---------- Unified front ----------
def save_dataset(df: pd.DataFrame,
                 path: str,
                 *,
                 relation: str = "dataset",
                 target_col: str | None = None,
                 nominal_max_card: int = 50,
                 include_flags: str = "auto",
                 drop_constant_cols: bool = True,
                 na_rep: str | None = None,
                 float_format: str | None = None,
                 sep: str = ",",
                 encoding: str = "utf-8") -> None:
    """
    CSV or ARFF depending on extension.
    CSV options: na_rep, float_format, sep, encoding
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        save_as_csv(
            df, path, target_col=target_col,
            include_flags=include_flags, drop_constant_cols=drop_constant_cols,
            na_rep=na_rep, float_format=float_format, sep=sep, encoding=encoding
        )
    elif ext == ".arff":
        save_as_arff(
            df, path, relation=relation, target_col=target_col,
            nominal_max_card=nominal_max_card,
            include_flags=include_flags, drop_constant_cols=drop_constant_cols
        )
    else:
        raise ValueError("Extension non supportée. Utilise .csv ou .arff")





def save_normalized_dataset(
    X_transformed_df: pd.DataFrame,
    y: pd.Series,
    path: str,
    *,
    target_name: str = "Class",
    relation: str = "normalized",
    na_rep: str | None = None,
    float_format: str | None = None,
    sep: str = ",",
    encoding: str = "utf-8",
    include_flags: str = "keep",      # "drop" | "auto" | "keep" (utile si tu gardes des flags dans X_transformed_df)
    drop_constant_cols: bool = False  # souvent False ici (les colonnes OHE peuvent être “constantes” selon le split)
):
    """
    Sauvegarde X normalisé (+ la cible) en CSV/ARFF selon l'extension du chemin.
    """
    df_out = pd.concat([X_transformed_df.reset_index(drop=True),
                        y.reset_index(drop=True).rename(target_name)], axis=1)

    # Utilise les helpers génériques que tu as déjà (save_dataset)
    save_dataset(
        df_out,
        path,
        relation=relation,
        target_col=target_name,
        include_flags=include_flags,
        drop_constant_cols=drop_constant_cols,
        na_rep=na_rep,
        float_format=float_format,
        sep=sep,
        encoding=encoding,
    )
