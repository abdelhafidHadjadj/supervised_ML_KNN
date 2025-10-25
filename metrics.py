import numpy as np
from collections import Counter
import matplotlib.pyplot as plt





def accuracy_custom(y_true, y_pred):
    """
    Calcule l'accuracy (exactitude).
    
    Formule: Accuracy = (Nombre de prédictions correctes) / (Total de prédictions)
    
    Explication:
    Mesure le pourcentage de prédictions correctes. Simple mais peut être
    trompeuse avec des classes déséquilibrées.
    
    Exemple: Si 90% des données sont de classe A, un modèle qui prédit
    toujours A aura 90% d'accuracy sans rien apprendre.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.sum(y_true == y_pred) / len(y_true)


def confusion_matrix_custom(y_true, y_pred, labels=None):
    """
    Calcule la matrice de confusion.
    
    Structure:
                Prédit Classe 0  Prédit Classe 1
    Vrai Classe 0      TN              FP
    Vrai Classe 1      FN              TP
    
    Explication:
    - TN (True Negative): Correctement prédit comme négatif
    - TP (True Positive): Correctement prédit comme positif
    - FP (False Positive): Incorrectement prédit comme positif (Erreur Type I)
    - FN (False Negative): Incorrectement prédit comme négatif (Erreur Type II)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    
    n_labels = len(labels)
    cm = np.zeros((n_labels, n_labels), dtype=int)
    
    # Crée un mapping label -> index
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    
    # Remplit la matrice
    for true_val, pred_val in zip(y_true, y_pred):
        true_idx = label_to_idx[true_val]
        pred_idx = label_to_idx[pred_val]
        cm[true_idx, pred_idx] += 1
    
    return cm


def precision_recall_f1_custom(y_true, y_pred, average='binary', pos_label=1):
    """
    Calcule Precision, Recall et F1-Score.
    
    FORMULES:
    ---------
    Precision = TP / (TP + FP)
      → Parmi ce que j'ai prédit positif, combien sont vraiment positifs?
      → Mesure la qualité des prédictions positives
    
    Recall = TP / (TP + FN)
      → Parmi tous les vrais positifs, combien ai-je trouvé?
      → Mesure la capacité à trouver tous les positifs
    
    F1-Score = 2 × (Precision × Recall) / (Precision + Recall)
      → Moyenne harmonique de Precision et Recall
      → Bon compromis entre les deux métriques
    
    EXEMPLE CONCRET:
    ---------------
    Détection de spam (100 emails):
    - 20 vrais spams, 80 vrais non-spams
    - Modèle prédit 25 emails comme spam
    - Parmi ces 25, seulement 15 sont vraiment des spams
    
    TP = 15 (spams correctement détectés)
    FP = 10 (non-spams incorrectement marqués comme spam)
    FN = 5 (spams manqués)
    TN = 70 (non-spams correctement identifiés)
    
    Precision = 15/(15+10) = 0.60 → 60% des "spams détectés" sont vrais
    Recall = 15/(15+5) = 0.75 → 75% des vrais spams ont été trouvés
    F1 = 2×(0.60×0.75)/(0.60+0.75) = 0.667
    
    Paramètres:
    -----------
    average : 'binary', 'macro', 'micro'
      - 'binary': pour classification binaire
      - 'macro': moyenne non pondérée (chaque classe compte pareil)
      - 'micro': compte global (favorise les classes majoritaires)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    if average == 'binary':
        # Cas binaire simple
        tp = np.sum((y_true == pos_label) & (y_pred == pos_label))
        fp = np.sum((y_true != pos_label) & (y_pred == pos_label))
        fn = np.sum((y_true == pos_label) & (y_pred != pos_label))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (2 * precision * recall / (precision + recall) 
              if (precision + recall) > 0 else 0)
        
        return precision, recall, f1
    
    elif average == 'macro':
        # Macro-average: calcule métrique pour chaque classe puis moyenne
        classes = np.unique(y_true)
        precisions, recalls, f1s = [], [], []
        
        for cls in classes:
            # Traite chaque classe comme positive
            tp = np.sum((y_true == cls) & (y_pred == cls))
            fp = np.sum((y_true != cls) & (y_pred == cls))
            fn = np.sum((y_true == cls) & (y_pred != cls))
            
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)
        
        return np.mean(precisions), np.mean(recalls), np.mean(f1s)
    
    elif average == 'micro':
        # Micro-average: somme globale des TP, FP, FN
        tp = np.sum(y_true == y_pred)
        fp = np.sum(y_true != y_pred)
        fn = fp  # En micro, FP = FN
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = precision  # En micro, precision = recall = accuracy
        f1 = precision
        
        return precision, recall, f1


def roc_auc_custom(y_true, y_score, pos_label=None):
    """
    ROC/AUC binaire sans sklearn.
    - y_true: étiquettes (0/1 ou autres)
    - y_score: score/proba pour la classe positive
    Retourne: auc, fpr, tpr (toutes deux croissantes), toujours avec (0,0) et (1,1)
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)

    # déterminer la classe positive
    if pos_label is None:
        labs = np.unique(y_true)
        if len(labs) != 2:
            raise ValueError("ROC binaire: deux classes requises.")
        pos_label = labs[-1]

    y = (y_true == pos_label).astype(int)

    # tri par score décroissant
    order = np.argsort(-y_score)
    y = y[order]
    scores = y_score[order]

    # cumuls TP/FP (seuil qui descend)
    P = y.sum()
    N = len(y) - P
    tp_cum = np.cumsum(y)                # chaque positif rencontré augmente TP
    fp_cum = np.cumsum(1 - y)            # chaque négatif rencontré augmente FP

    # points uniquement quand le score change
    distinct = np.r_[True, scores[1:] != scores[:-1]]
    tp = tp_cum[distinct]
    fp = fp_cum[distinct]

    # ajouter l'origine (0,0) et la fin (1,1)
    tp = np.r_[0, tp, P]
    fp = np.r_[0, fp, N]

    # ratios
    tpr = tp / (P if P > 0 else 1)
    fpr = fp / (N if N > 0 else 1)

    # aire par trapèzes
    auc = float(np.trapz(tpr, fpr))
    return auc, fpr, tpr


def plot_confusion_matrix_custom(cm, labels, title="Matrice de Confusion"):
    """
    Visualise la matrice de confusion avec des annotations.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap='Blues', aspect='auto')
    
    # Ajoute colorbar
    plt.colorbar(im, ax=ax)
    
    # Configure les axes
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    
    # Rotation des labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Ajoute les valeurs dans les cellules
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = ax.text(j, i, str(cm[i, j]),
                          ha="center", va="center",
                          color="white" if cm[i, j] > cm.max()/2 else "black",
                          fontsize=12, fontweight='bold')
    
    ax.set_xlabel('Prédictions', fontsize=12)
    ax.set_ylabel('Vraies Valeurs', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def plot_roc_curve_custom(fpr, tpr, auc, title="Courbe ROC"):
    """
    Trace la courbe ROC avec l'AUC.
    """
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Hasard (AUC = 0.5)')
    
    plt.xlabel('Taux de Faux Positifs (FPR)', fontsize=12)
    plt.ylabel('Taux de Vrais Positifs (TPR)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
