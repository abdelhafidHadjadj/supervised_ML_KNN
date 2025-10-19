import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import os
from typing import Sequence, Optional, Tuple
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.pipeline import Pipeline

# ============================================================================
# FONCTION : CHARGEMENT ARFF DYNAMIQUE
# ============================================================================

def charger_arff(fichier):
    """
    Charge un fichier ARFF et extrait :
    - Les données brutes (sans conversion de type)
    - Les métadonnées (noms et types des colonnes)
    - Les numéros de ligne (pour traçabilité)
    
    Retourne:
        df_brut : DataFrame avec toutes les données
        types_colonnes : Dictionnaire {nom_colonne: type_arff}
    """
    print("="*70)
    print(" CHARGEMENT DU FICHIER ARFF")
    print("="*70)
    
    # Lire le fichier
    with open(fichier, 'r', encoding='utf-8') as f:
        lignes = f.readlines()
    
    print(f"✅ Fichier lu : {len(lignes)} lignes\n")
    
    # ========================================================================
    # ÉTAPE 1 : EXTRAIRE LES MÉTADONNÉES (@attribute)
    # ========================================================================
    
    colonnes = []
    types_colonnes = {}
    
    print("📋 Extraction des colonnes (@attribute) :")
    
    for ligne in lignes:
        ligne_clean = ligne.strip()
        
        # Chercher @attribute
        if ligne_clean.lower().startswith('@attribute'):
            # Extraire nom et type avec regex
            match = re.match(
                r"@attribute\s+['\"]?([^'\"{\s]+)['\"]?\s+(.+)", 
                ligne_clean, 
                re.IGNORECASE
            )
            
            if match:
                nom_col = match.group(1).strip()
                type_col = match.group(2).strip()
                
                colonnes.append(nom_col)
                types_colonnes[nom_col] = type_col
                
                print(f"   ✓ {nom_col:15s} → {type_col}")
    
    print(f"\n✅ {len(colonnes)} colonnes détectées\n")
    
    # ========================================================================
    # ÉTAPE 2 : EXTRAIRE LES DONNÉES (@data)
    # ========================================================================
    
    # Trouver où commence @data
    debut_data = 0
    for i, ligne in enumerate(lignes):
        if ligne.strip().lower().startswith('@data'):
            debut_data = i + 1
            break
    
    print(f"📊 Extraction des données (ligne {debut_data} → fin) :")
    
    donnees_brutes = []
    numeros_lignes = []
    
    for i, ligne in enumerate(lignes[debut_data:], start=debut_data + 1):
        ligne_strip = ligne.strip()
        
        # Ignorer lignes vides et commentaires
        if not ligne_strip or ligne_strip.startswith('%'):
            continue
        
        # Séparer par virgule
        valeurs = ligne_strip.split(',')
        
        donnees_brutes.append(valeurs)
        numeros_lignes.append(i)
    
    print(f"   ✓ {len(donnees_brutes)} lignes de données extraites\n")
    
    # ========================================================================
    # ÉTAPE 3 : CRÉER LE DATAFRAME
    # ========================================================================
    
    df_brut = pd.DataFrame(donnees_brutes, columns=colonnes)
    df_brut['__ligne_fichier__'] = numeros_lignes  # Colonne pour traçabilité
    
    print("="*70)
    print(f"✅ CHARGEMENT TERMINÉ")
    print(f"   Shape : {df_brut.shape}")
    print(f"   Colonnes : {list(df_brut.columns[:-1])}")  # Sans __ligne_fichier__
    print("="*70)
    
    return df_brut, types_colonnes






def detecter_valeurs_manquantes(df_brut: pd.DataFrame):
    """
    Détecte les valeurs manquantes (symboles usuels, vides, NaN, ±inf).
    Ne marque pas 'non-numérique' comme manquant : ce sera géré au nettoyage.
    """
    print("\n🔍 DÉTECTION DES VALEURS MANQUANTES")
    print("=" * 70)

    # 1) Colonne de traçabilité (si présente)
    trace_col = None
    if '__ligne_fichier__' in df_brut.columns:
        trace_col = '__ligne_fichier__'
    elif 'ligne_fichier' in df_brut.columns:
        trace_col = 'ligne_fichier'

    # 2) Dictionnaire des symboles usuels de valeurs manquantes
    valeurs_manquantes_possibles = {
        '?','??','???',
        'NaN','nan','NAN',
        'NA','na','N/A','n/a',
        'None','none','NONE',
        'NULL','null','Null',
        'missing','Missing',
        '',' ','  ',
        '-','--','---'
    }
    print(f"Recherche de {len(valeurs_manquantes_possibles)} types de valeurs manquantes (symboles)…")

    # 3) Colonnes à analyser
    colonnes_a_analyser = [c for c in df_brut.columns if c != trace_col]

    rapport_manquantes = {}

    for col in colonnes_a_analyser:
        print(f"\n{'='*70}\n📊 COLONNE: {col}\n{'='*70}")
        problemes = []
        serie = df_brut[col]

        # On parcourt par position pour rester aligné avec iloc
        for pos, valeur in enumerate(serie.values):
            valeur_str = ("" if pd.isna(valeur) else str(valeur).strip())

            est_manquante = False
            type_manquant = None

            # A) symboles & vides
            if valeur_str in valeurs_manquantes_possibles:
                est_manquante = True
                type_manquant = f"Symbole: '{valeur_str or 'vide'}'"

            # B) NaN natif pandas
            elif pd.isna(valeur):
                est_manquante = True
                type_manquant = "NaN (pandas)"

            # C) ±inf / NaN numérique (si convertible)
            else:
                try:
                    v = float(valeur_str)
                    if np.isinf(v):
                        est_manquante = True
                        type_manquant = "Infini"
                    elif np.isnan(v):
                        est_manquante = True
                        type_manquant = "NaN (numérique)"
                except Exception:
                    # On NE marque pas 'non-numérique' comme manquant ici.
                    pass

            if est_manquante:
                # Récupérer le n° de ligne du fichier si dispo
                ligne_fichier = None
                if trace_col is not None:
                    try:
                        ligne_fichier = df_brut.iloc[pos][trace_col]
                    except Exception:
                        ligne_fichier = None

                problemes.append({
                    'index': pos,  # index relatif dans le DF
                    'ligne_fichier': ligne_fichier,
                    'valeur_brute': repr(valeur),
                    'type_probleme': type_manquant
                })

        nb = len(problemes)
        if nb > 0:
            print(f"\n⚠️  {nb} VALEURS MANQUANTES DÉTECTÉES ({nb/len(df_brut)*100:.2f}%)")
            print(f"\n   Détails des {min(nb, 10)} premières:")
            print(f"   {'Index':>6} | {'Ligne':>6} | {'Valeur':>15} | {'Type de problème'}")
            print(f"   {'-'*70}")
            for p in problemes[:10]:
                print(f"   {p['index']:>6} | {str(p['ligne_fichier']):>6} | {p['valeur_brute']:>15} | {p['type_probleme']}")
            if nb > 10:
                print(f"   ... et {nb - 10} autres")
        else:
            print("✅ Aucune valeur manquante détectée")

        rapport_manquantes[col] = problemes

    return rapport_manquantes




def resumer_valeurs_manquantes(rapport: dict, df_brut: pd.DataFrame | None = None):
    print("\n" + "="*70)
    print(" RÉSUMÉ GÉNÉRAL DES VALEURS MANQUANTES")
    print("="*70)

    # Prefer the exact n from df_brut
    if df_brut is not None:
        n = len(df_brut)
    else:
        # Try meta saved by detector
        meta = rapport.get('__meta__', {})
        n = meta.get('n_total', 0)

    total_problemes = sum(len(lst) for lst in rapport.values() if not isinstance(lst, dict))
    if total_problemes == 0:
        print("\n✅ AUCUNE VALEUR MANQUANTE DÉTECTÉE DANS LE DATASET")
        return

    print(f"\n⚠️  TOTAL: {total_problemes} valeurs manquantes détectées")

    rows = []
    for col, lst in rapport.items():
        if col == '__meta__':  # skip metadata
            continue
        nb = len(lst)
        if nb > 0:
            pct = (nb / n * 100) if n else float('nan')
            rows.append((col, nb, pct))

    rows.sort(key=lambda x: x[1], reverse=True)

    print(f"\n📊 Répartition par colonne:")
    print(f"   {'Colonne':>20} | {'Nb manquantes':>15} | {'Pourcentage':>12}")
    print(f"   {'-'*55}")
    for col, nb, pct in rows:
        print(f"   {col:>20} | {nb:>15} | {pct:>11.2f}%")

    print(f"\n🔍 Types de problèmes détectés:")
    types = {}
    for lst in rapport.values():
        if isinstance(lst, dict):  # skip meta
            continue
        for p in lst:
            t = p.get('type_probleme', 'Inconnu')
            types[t] = types.get(t, 0) + 1
    for t, count in sorted(types.items(), key=lambda x: x[1], reverse=True):
        print(f"   - {t}: {count} occurrence(s)")


# ============================================================================
# ÉTAPE 4 : STRATÉGIES DE TRAITEMENT
# ============================================================================
def afficher_strategies_traitement(
    rapport: dict,
    df_brut: pd.DataFrame | None = None,
    *,
    types_colonnes: dict | None = None,
    target_col: str = "class"
):
    """
    Propose des stratégies de traitement des valeurs manquantes par colonne.

    Paramètres
    ----------
    rapport : dict  # sortie de detecter_valeurs_manquantes
    df_brut : DataFrame (recommandé) pour calculer les % correctement
    types_colonnes : dict optionnel {col: type_arff} (ex: 'numeric', '{yes,no}', 'string', ...)
    target_col : nom de la variable cible (par défaut 'class')
    """
    if rapport is None or not isinstance(rapport, dict):
        raise ValueError("`rapport` must be the dict returned by detecter_valeurs_manquantes(). "
                         "Did you overwrite it with the output of resumer_valeurs_manquantes() ?")

  
  
    print("\n" + "="*70)
    print(" STRATÉGIES DE TRAITEMENT RECOMMANDÉES")
    print("="*70)

    # 1) Déterminer n (taille dataset)
    if df_brut is not None:
        n = len(df_brut)
    else:
        meta = rapport.get("__meta__", {})
        n = meta.get("n_total", 0)

    if not n:
        print("⚠️  Impossible d'estimer la taille du dataset. Passe df_brut=...")
        return

    # 2) Helpers pour décider numérique vs catégoriel
    def is_categorical(col: str) -> bool:
        if types_colonnes:
            t = types_colonnes.get(col, "").lower()
            # Nominal {a,b} ou string
            if t.startswith("{") and t.endswith("}"):
                return True
            if "string" in t:
                return True
            if "date" in t:
                return True
            # numeric / real / integer -> numérique
            if any(k in t for k in ("numeric", "real", "integer")):
                return False
        # Fallback heuristique : si >95% des valeurs convertibles en nombre => numérique
        if df_brut is not None and col in df_brut.columns:
            s = pd.to_numeric(df_brut[col], errors="coerce")
            ratio_num = s.notna().mean()
            return ratio_num < 0.95
        # Par défaut
        return False

    # 3) Boucle colonnes
    for col, problemes in rapport.items():
        if col == "__meta__":
            continue
        nb = len(problemes)
        if nb == 0:
            continue

        pct = nb / n * 100
        cat = is_categorical(col)

        print(f"\n📌 {col.upper()}:  ({nb} valeurs manquantes, {pct:.2f}%)")

        # Cible
        if col == target_col:
            print("   ⚠️ Variable cible")
            print("   ❌ Recommandation: SUPPRIMER les lignes où la cible est manquante.")
            print("      (Éviter d'imputer la cible pour ne pas biaiser l'entraînement.)")
            continue

        # Recos par gravité + type
        if pct < 5:
            print("   ✅ Peu de valeurs manquantes (<5%)")
            if cat:
                print("   💡 Imputation: MODE (valeur la plus fréquente).")
                print("      Alternative: suppression de lignes (impact faible).")
            else:
                print("   💡 Imputation: MÉDIANE (robuste) ou MOYENNE.")
                print("      Alternative: suppression de lignes (impact faible).")

        elif pct < 30:
            print("   ⚠️ Proportion modérée (5–30%)")
            if cat:
                print("   💡 Imputation: MODE. Ajouter éventuellement un indicateur 'is_missing'.")
            else:
                print("   💡 Imputation: MÉDIANE (souvent mieux si asymétrie) ou MOYENNE.")
                print("      Bonus: ajouter un indicateur binaire 'is_missing_col'.")

        else:
            print("   ❌ Beaucoup de valeurs manquantes (≥30%)")
            if cat:
                print("   💡 Options:")
                print("      1) MODE + indicateur 'is_missing_col'.")
                print("      2) Si peu informative: envisager SUPPRESSION de la colonne.")
            else:
                print("   💡 Options:")
                print("      1) Imputation avancée (KNNImputer, MICE/IterativeImputer).")
                print("      2) MODELES tolérants aux NaN (selon algo) + indicateur 'is_missing'.")
                print("      3) Si colonne peu utile / très bruitée: SUPPRESSION (dernier recours).")

        # Petits rappels utiles
        if not cat and df_brut is not None and col in df_brut.columns:
            s = pd.to_numeric(df_brut[col], errors="coerce")
            if (s == 0).sum() > 0:
                print("   🔎 Rappel: vérifie si '0' est valide physiologiquement. Sinon, traite-les en NaN avant imputation.")

import numpy as np
import pandas as pd

def nettoyer_donnees_manuel(
    df_brut: pd.DataFrame,
    rapport: dict | None = None,
    *,
    # stratégie globale si une colonne n'a pas de stratégie dédiée
    strategie_globale: str = "median",      # "median" | "mean" | "mode" | "constant" | "drop_col" | "drop_rows"
    # stratégies fines par colonne
    strategies_par_colonne: dict | None = None,   # ex: {"PROTIME":"median","STEROID":"mode"}
    # colonnes numériques à considérer (sinon déduction heuristique)
    colonnes_numeriques: list | None = None,
    # colonnes catégorielles (facultatif, utile pour forcer le dtype string/category en sortie)
    colonnes_categorielles: list | None = None,
    # valeurs à considérer comme manquantes avant imputation
    tokens_manquants: set | None = None,          # ex: {"?","", "NA", "NaN"}
    # valeurs invalides spécifiques (→ NaN) par colonne (ex: zéros physiologiquement impossibles)
    valeurs_invalides: dict | None = None,        # ex: {"plas":[0], "mass":[0]}
    # valeur constante si "constant" est choisi pour certaines colonnes
    constantes: dict | None = None,               # ex: {"ALBUMIN": 0.0, "STEROID": "no"}
    # nom de la cible (les lignes avec cible manquante seront supprimées)
    target_col: str = "class",
    # créer un indicateur binaire *_is_missing (après normalisation)
    add_missing_flags: bool = True,
    # forcer les types en sortie (numériques → Float64, catégorielles → string)
    enforce_types: bool = True
) -> tuple[pd.DataFrame, dict]:
    """
    Nettoyage manuel et contrôlé des données :
    1) Normalise les tokens/valeurs invalides en NA (dtypes 'nullable' pour éviter les FutureWarning).
    2) (Optionnel) Ajoute des flags *_is_missing après normalisation.
    3) Imputation par colonne (median/mean/mode/constant) OU suppression (drop_col / drop_rows).
    4) Supprime les lignes où la cible est manquante.
    5) Retire la colonne de traçabilité si présente.
    6) (Optionnel) Force les dtypes: numériques -> Float64, catégorielles -> string.

    Retourne (df_nettoye, dtypes_dict)
    """

    # -------------------- helpers internes --------------------
    def _trace_col(df):
        if "__ligne_fichier__" in df.columns: return "__ligne_fichier__"
        if "ligne_fichier" in df.columns: return "ligne_fichier"
        return None

    def _is_numeric_col(df, col):
        if colonnes_numeriques is not None:
            return col in colonnes_numeriques
        # heuristique : >=95% convertibles en float
        s = pd.to_numeric(df[col], errors="coerce")
        return s.notna().mean() >= 0.95

    def _fill_value(series: pd.Series, method: str, const=None):
        """Calcule la valeur d'imputation selon la méthode."""
        method = method.lower()
        if method == "constant":
            if const is None:
                raise ValueError(f"Valeur 'constant' manquante pour {series.name}.")
            return const
        if method == "mode":
            m = series.mode(dropna=True)
            return m.iloc[0] if len(m) else None
        if method in ("median", "mean"):
            s = pd.to_numeric(series, errors="coerce").dropna()
            if len(s) == 0:
                return None
            if method == "median":
                vals = np.sort(s.values); n = len(vals)
                return (vals[n//2-1] + vals[n//2]) / 2 if n % 2 == 0 else vals[n//2]
            else:
                return float(np.sum(s) / len(s))
        if method in ("drop_col", "drop_rows"):
            return method
        raise ValueError(f"Méthode inconnue: {method}")

    # -------------------- préparation --------------------
    df = df_brut.copy()
    trace_col = _trace_col(df)

    if tokens_manquants is None:
        tokens_manquants = {
            "?", "??", "???",
            "NaN", "nan", "NAN",
            "NA", "na", "N/A", "n/a",
            "None", "none", "NONE",
            "NULL", "null", "Null",
            "missing", "Missing",
            "", " ", "  ", "-", "--", "---"
        }
    if strategies_par_colonne is None:
        strategies_par_colonne = {}
    if constantes is None:
        constantes = {}
    if valeurs_invalides is None:
        valeurs_invalides = {}
    if colonnes_categorielles is None:
        colonnes_categorielles = []

    # -------------------- 1) normaliser -> NA (dtypes 'nullable') --------------------
    for col in df.columns:
        if col == trace_col:
            continue

        s_str = df[col].astype(str).str.strip()

        if _is_numeric_col(df, col):
            # Passe la colonne en Float64 (nullable) pour accepter NA
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Float64")
            # tokens -> NA
            mask_tokens = s_str.isin(tokens_manquants)
            df.loc[mask_tokens, col] = pd.NA
            # NaN/±inf détectés par conversion -> NA
            s_num = pd.to_numeric(s_str, errors="coerce")
            mask_num = s_num.isna() | np.isinf(s_num)
            df.loc[mask_num, col] = pd.NA
        else:
            # Catégoriel / texte → dtype "string" (nullable)
            df[col] = df[col].astype("string")
            mask_tokens = s_str.isin(tokens_manquants)
            df.loc[mask_tokens, col] = pd.NA

    # -------------------- 2) valeurs invalides spécifiques -> NA --------------------
    for col, inval_list in valeurs_invalides.items():
        if col in df.columns:
            try:
                df.loc[df[col].isin(inval_list), col] = pd.NA
            except Exception:
                df.loc[df[col].astype(str).isin([str(x) for x in inval_list]), col] = pd.NA

    # -------------------- 3) flags manquants (APRES normalisation) --------------------
    if add_missing_flags:
        for col in list(df.columns):
            if col == trace_col or col.endswith("_is_missing") or col == target_col:
                continue
            df[f"{col}_is_missing"] = df[col].isna().astype("Int8")  # 0/1 nullable

    # -------------------- 4) imputation / suppression par colonne --------------------
    print("\n" + "="*70)
    print(" NETTOYAGE DES DONNÉES (manuel)")
    print("="*70)

    for col in list(df.columns):
        if col == trace_col or col.endswith("_is_missing") or col == target_col:
            continue

        method = strategies_par_colonne.get(col, strategie_globale).lower()

        # suppression de colonne
        if method == "drop_col":
            df.drop(columns=[col], inplace=True)
            print(f"   🗑️  Colonne supprimée: {col}")
            continue

        na_count = int(df[col].isna().sum())
        if na_count == 0:
            print(f"   ✅ {col}: aucune imputation nécessaire")
            continue

        if method == "drop_rows":
            before = len(df)
            df = df[df[col].notna()]
            print(f"   🗑️  Lignes supprimées pour {col}: {before - len(df)}")
            continue

        const = constantes.get(col)
        fill_val = _fill_value(df[col], method, const)

        if fill_val is None:
            print(f"   ⚠️  {col}: imputation impossible (toutes valeurs NA). Recommande 'drop_col'.")
            continue

        df[col] = df[col].fillna(fill_val)
        how = f"{method}={repr(fill_val)}" if method != "constant" else f"constant={repr(fill_val)}"
        print(f"   🧩 {col}: {na_count} valeurs imputées ({how})")

    # -------------------- 5) supprimer lignes avec cible manquante --------------------
    if target_col in df.columns:
        nb_avant = len(df)
        df = df[df[target_col].notna() & (df[target_col].astype(str).str.strip() != "")]
        nb_apres = len(df)
        nb_supprimes = nb_avant - nb_apres
        if nb_supprimes > 0:
            print(f"\n   ❌ Lignes supprimées (cible manquante): {nb_supprimes}")
        else:
            print(f"\n   ✅ Aucune ligne supprimée pour la cible '{target_col}'")

    # -------------------- 6) nettoyage final & enforcement des types --------------------
    if trace_col and trace_col in df.columns:
        df = df.drop(columns=[trace_col])

    if enforce_types:
        # Forcer les numériques demandés en Float64
        if colonnes_numeriques is not None:
            for c in colonnes_numeriques:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce").astype("Float64")
        else:
            # si pas fourni, force toute colonne détectée comme numérique
            for c in df.columns:
                try:
                    if _is_numeric_col(df, c):
                        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Float64")
                except Exception:
                    pass
        # Forcer les catégorielles demandées en string (si fourni)
        if colonnes_categorielles:
            for c in colonnes_categorielles:
                if c in df.columns:
                    df[c] = df[c].astype("string")

    dtypes_ = {c: str(t) for c, t in df.dtypes.items()}

    print(f"\n📊 Dataset nettoyé → {df.shape[0]} lignes, {df.shape[1]} colonnes")
    return df, dtypes_

def visualiser_valeurs_manquantes(
    rapport: dict | None,
    df_brut: pd.DataFrame,
    *,
    top: int | None = None,
    savepath: str | None = "results/figures/valeurs_manquantes.png",
    show: bool = True,
    tokens_manquants: set | None = None
):
    """
    Visualise les valeurs manquantes par colonne (nombre & pourcentage).
    - Si 'rapport' est None (ou vide), on le reconstruit à partir de df_brut.
    - Ignore la colonne de traçabilité ('__ligne_fichier__' / 'ligne_fichier').

    Paramètres
    ----------
    rapport : dict | None    -> sortie de detecter_valeurs_manquantes(df) OU None
    df_brut : pd.DataFrame   -> DataFrame source
    top : int | None         -> afficher seulement les top colonnes
    savepath : str | None    -> chemin de sauvegarde (None = pas de sauvegarde)
    show : bool              -> plt.show()
    tokens_manquants : set   -> liste de tokens considérés comme manquants
    """
    print("\n📊 VISUALISATION DES VALEURS MANQUANTES")
    print("-" * 70)

    if tokens_manquants is None:
        tokens_manquants = {
            "?", "??", "???",
            "NaN", "nan", "NAN",
            "NA", "na", "N/A", "n/a",
            "None", "none", "NONE",
            "NULL", "null", "Null",
            "missing", "Missing",
            "", " ", "  ", "-", "--", "---"
        }

    n = len(df_brut)

    # colonne de traçabilité éventuelle
    trace_col = "__ligne_fichier__" if "__ligne_fichier__" in df_brut.columns else (
        "ligne_fichier" if "ligne_fichier" in df_brut.columns else None
    )

    # -- si rapport manquant/None : le reconstruire depuis df_brut
    if not rapport:  # None ou dict vide
        reconstruit = {}
        for col in df_brut.columns:
            if trace_col and col == trace_col:
                continue
            problemes = []
            # détecter les manquants via df_brut
            for i, v in enumerate(df_brut[col].values):
                s = "" if pd.isna(v) else str(v).strip()
                est_nan = pd.isna(v)
                est_token = s in tokens_manquants
                # essayer numeric NaN/inf (si convertissable)
                est_num_bad = False
                try:
                    x = float(s)
                    est_num_bad = (np.isinf(x) or np.isnan(x))
                except Exception:
                    pass
                if est_nan or est_token or est_num_bad:
                    problemes.append({"index": i, "valeur_brute": repr(v), "type_probleme": "auto"})
            reconstruit[col] = problemes
        rapport = reconstruit

    # construire les lignes (col, nb, %)
    rows = []
    for col, lst in rapport.items():
        if col == "__meta__":
            continue
        if trace_col and col == trace_col:
            continue
        nb = len(lst)
        pct = (nb / n * 100) if n else 0.0
        rows.append((col, nb, pct))

    if not rows:
        print("✅ Aucune valeur manquante détectée.")
        return

    dfm = pd.DataFrame(rows, columns=["colonne", "nb", "pct"]).sort_values("nb", ascending=False)
    if top is not None:
        dfm = dfm.head(top)

    colonnes = dfm["colonne"].tolist()
    comptes  = dfm["nb"].tolist()
    pourc    = dfm["pct"].tolist()

    # figure dimensionnée selon nb de colonnes
    width = max(10, 0.6 * len(colonnes) + 6)
    fig, axes = plt.subplots(1, 2, figsize=(width, 5))

    # 1) Nombres absolus
    axes[0].bar(colonnes, comptes)
    axes[0].set_xlabel("Colonnes")
    axes[0].set_ylabel("Nb de valeurs manquantes")
    axes[0].set_title("Valeurs manquantes par colonne")
    axes[0].tick_params(axis='x', rotation=60)

    # 2) Pourcentages
    axes[1].bar(colonnes, pourc)
    axes[1].set_xlabel("Colonnes")
    axes[1].set_ylabel("Pourcentage (%)")
    axes[1].set_title("Pourcentage de valeurs manquantes")
    axes[1].tick_params(axis='x', rotation=60)
    axes[1].axhline(y=5,  linestyle='--', linewidth=1)
    axes[1].axhline(y=30, linestyle='--', linewidth=1)

    plt.tight_layout()

    if savepath:
        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"✅ Graphique sauvegardé → {savepath}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    # aperçu console
    print("\nAperçu (trié décroissant):")
    print(dfm.to_string(index=False))




def build_preprocessor_no_split(
    cat_cols: Sequence[str],
    num_cols: Sequence[str],
    flag_cols: Optional[Sequence[str]] = None,
    *,
    scaler: str = "zscore",     # "zscore" | "minmax" | "robust"
    minmax_range: tuple[float, float] = (0.0, 1.0),
    robust_q: tuple[float, float] = (25.0, 75.0)  # IQR: percentiles pour RobustScaler
) -> ColumnTransformer:
    """
    - cat_cols  -> OneHotEncoder(handle_unknown='ignore', dense)
    - num_cols  -> scaler au choix: zscore | minmax | robust
    - flag_cols -> passthrough
    """
    if flag_cols is None:
        flag_cols = []

    scaler = scaler.lower()
    if scaler == "zscore":
        num_scaler = StandardScaler()
    elif scaler == "minmax":
        num_scaler = MinMaxScaler(feature_range=minmax_range)
    elif scaler == "robust":
        q_min, q_max = robust_q
        num_scaler = RobustScaler(quantile_range=(q_min, q_max))
    else:
        raise ValueError("scaler doit être 'zscore', 'minmax' ou 'robust'.")

    preproc = ColumnTransformer(
        transformers=[
            ("cat", Pipeline([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), list(cat_cols)),
            ("num", Pipeline([("sc", num_scaler)]), list(num_cols)),
            ("flags", "passthrough", list(flag_cols)),
        ],
        remainder="drop"
    )
    return preproc


def encode_and_normalize_no_split(
    df_clean: pd.DataFrame,
    *,
    target_col: str = "Class",
    cat_cols: Sequence[str],
    num_cols: Sequence[str],
    scaler: str = "zscore",                # "zscore" | "minmax" | "robust"
    minmax_range: tuple[float,float] = (0.0, 1.0),
    robust_q: tuple[float,float] = (25.0, 75.0),
) -> Tuple[np.ndarray, pd.Series, ColumnTransformer, list, pd.DataFrame, pd.DataFrame]:
    """
    Fit/transform sur TOUT le dataset (⚠️ pour l’exploration; pour l’entraînement, fitter sur le train).
    Retourne:
      X_proc (ndarray), y (Series), preproc (fitté), feature_names (list),
      X_proc_df (DataFrame transformé), X_num_std_df (seulement numériques normalisés)
    """
    y = df_clean[target_col].astype(str)
    X = df_clean.drop(columns=[target_col])

    flag_cols = [c for c in X.columns if c.endswith("_is_missing")]

    preproc = build_preprocessor_no_split(
        cat_cols, num_cols, flag_cols,
        scaler=scaler, minmax_range=minmax_range, robust_q=robust_q
    )
    preproc.fit(X)
    X_proc = preproc.transform(X)

    # Noms des features après transformation
    feature_names = [n.replace("cat__", "").replace("num__", "").replace("flags__", "")
                     for n in preproc.get_feature_names_out()]
    X_proc_df = pd.DataFrame(X_proc, columns=feature_names, index=X.index)

    # Récupérer juste les colonnes NUM normalisées (pratique pour plots)
    num_feat_names = [n for n in feature_names if any(n.endswith(c) for c in num_cols)]
    X_num_std_df = X_proc_df[num_feat_names].copy()

    return X_proc, y, preproc, feature_names, X_proc_df, X_num_std_df
