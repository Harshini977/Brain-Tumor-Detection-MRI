import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize


def evaluate_model(model, val_gen, model_name, output_dir="results"):
    """Print classification report and save confusion-matrix and ROC plots."""
    os.makedirs(output_dir, exist_ok=True)

    # Use a non-shuffled generator so predictions line up with true labels.
    val_gen_fixed = val_gen
    val_gen_fixed.reset()

    y_true = val_gen_fixed.classes
    y_score = model.predict(val_gen_fixed)
    y_pred = np.argmax(y_score, axis=1)
    class_names = list(val_gen_fixed.class_indices.keys())

    print(f"\n{model_name} Classification Report\n")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_name.lower()}_confusion_matrix.png"))
    plt.close()

    # Multiclass ROC curve and AUC
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    fpr, tpr, roc_auc = {}, {}, {}

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure(figsize=(7, 6))
    for i in range(n_classes):
        plt.plot(
            fpr[i],
            tpr[i],
            label=f"{class_names[i]} (AUC = {roc_auc[i]:.2f})"
        )

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_name.lower()}_roc_curve.png"))
    plt.close()

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "class_names": class_names,
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True
        ),
        "confusion_matrix": cm,
        "roc_auc": roc_auc
    }


def plot_accuracy_comparison(histories, output_path="results/accuracy_comparison.png"):
    """Plot final validation accuracy from each model's Keras History object."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    model_names = list(histories.keys())
    accuracies = [history.history["val_accuracy"][-1] for history in histories.values()]

    plt.figure()
    plt.bar(model_names, accuracies)
    plt.xlabel("Models")
    plt.ylabel("Validation Accuracy")
    plt.title("Model Comparison - Accuracy")
    plt.ylim(0, 1)

    for i, value in enumerate(accuracies):
        plt.text(i, value + 0.01, f"{value:.2f}", ha="center")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
