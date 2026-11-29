"""Metrics and presentation figures for held-out predictions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

if __package__:
    from .data_loader import SEED, dataset, held_out, inventory
else:
    from data_loader import SEED, dataset, held_out, inventory

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FOUR_CLASS = ROOT / "data" / "raw" / "agyikepek_4_osztaly"



def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def metrics(truth, predicted, labels, names):
    if len(labels) != len(names) or len(set(names)) != len(names) or len(set(labels)) != len(labels):
        raise ValueError("Class order must have one distinct name per label")
    if not len(truth) or len(truth) != len(predicted):
        raise ValueError("Expected one prediction per test image")
    if (set(truth) | set(predicted)) - set(labels):
        raise ValueError("Unexpected label outside the declared class order")
    report = classification_report(truth, predicted, labels=labels, target_names=names,
                                   output_dict=True, zero_division=0)
    summary = {"accuracy": accuracy_score(truth, predicted)}
    for avg in ("macro", "weighted"):
        for key in ("precision", "recall", "f1-score"):
            summary[f"{avg}_{key}"] = report[f"{avg} avg"][key]
    return dict(summary, class_order=names, classification_report=report,
                confusion_matrix=confusion_matrix(truth, predicted, labels=labels).tolist())


def plot_matrix(result, title, path):
    display = ConfusionMatrixDisplay(np.array(result["confusion_matrix"]), display_labels=result["class_order"])
    display.plot(cmap="Blues", colorbar=False, values_format="d")
    display.ax_.set_title(title)
    save_figure(display.figure_, path)


def evaluate_cnn(model, names, folder):
    if model.output_shape[-1] != len(names):
        raise ValueError("Model outputs disagree with saved class order")
    hashes = set(json.loads((folder / "training_hashes.json").read_text(encoding="utf-8")))
    records, audit = held_out(inventory(FOUR_CLASS / "Testing", names), hashes)
    if len({r[1] for r in records}) != len(names):
        raise ValueError("Insufficient held-out class coverage after duplicate exclusion")
    truth, predicted, examples = [], [], {}
    for images, labels in dataset(records):
        logits = model(images, training=False)
        guesses = np.argmax(logits, axis=1)
        truth.extend(labels.numpy())
        predicted.extend(guesses)
        for i, label in enumerate(labels.numpy()):
            if label not in examples:
                examples[label] = (images[i].numpy().astype("uint8"), guesses[i])
    result = metrics(truth, predicted, list(range(len(names))), names)
    result["test_files"] = audit
    write_json(folder / "metrics.json", result)
    plot_matrix(result, "Four-class CNN · held-out test images", folder / "confusion.png")
    fig, axes = plt.subplots(1, len(examples), figsize=(3 * len(examples), 3), squeeze=False)
    for ax, (label, (image, guess)) in zip(axes.flat, sorted(examples.items())):
        ax.imshow(image)
        ax.set_title(f"Actual: {names[label]}\nPredicted: {names[guess]}")
        ax.axis("off")
    save_figure(fig, folder / "sample_predictions.png")


if __name__ == "__main__":
    import tensorflow as tf
    folder = RESULTS / "cnn"
    names = json.loads((folder / "class_order.json").read_text(encoding="utf-8"))
    evaluate_cnn(tf.keras.models.load_model(folder / "model.keras"), names, folder)
