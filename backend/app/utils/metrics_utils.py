from typing import Dict, List

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def compute_classification_metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict[str, object]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "precision": float(round(precision, 4)),
        "recall": float(round(recall, 4)),
        "f1_score": float(round(f1, 4)),
        "macro_f1": float(round(f1, 4)),
        "confusion_matrix": {
            "labels": labels,
            "matrix": cm.tolist(),
        },
    }
