"""Train the original four-class CNN on the supplied Training directory."""
import tensorflow as tf
from tensorflow.keras import layers, models

if __package__:
    from .data_loader import dataset, inventory, split_training
    from .evaluate import FOUR_CLASS, RESULTS, SEED, evaluate_cnn, plt, save_figure, write_json
else:
    from data_loader import dataset, inventory, split_training
    from evaluate import FOUR_CLASS, RESULTS, SEED, evaluate_cnn, plt, save_figure, write_json


def build_model():
    model = models.Sequential([layers.Input(shape=(128, 128, 3)), layers.Rescaling(1./255)])
    for filters in (32, 64, 128):
        model.add(layers.Conv2D(filters, (3, 3), activation="relu"))
        model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(4))
    model.compile(optimizer="adam", loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    return model


def train():
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    source = FOUR_CLASS / "Training"
    names = sorted(p.name for p in source.iterdir() if p.is_dir())
    if len(names) != 4:
        raise ValueError("Expected four training class folders")
    records = inventory(source, names)
    training, validation = split_training(records)
    folder = RESULTS / "cnn"
    folder.mkdir(parents=True, exist_ok=True)
    model = build_model()
    history = model.fit(dataset(training, shuffle=True), validation_data=dataset(validation),
                        epochs=10, verbose=2, shuffle=False).history
    model.save(folder / "model.keras")
    write_json(folder / "class_order.json", names)
    write_json(folder / "training_hashes.json", sorted({r[2] for r in records}))
    write_json(folder / "history.json", dict(history=history, seed=SEED,
               training_images=len(training), validation_images=len(validation)))
    for metric in ("accuracy", "loss"):
        fig, ax = plt.subplots(figsize=(7, 4))
        for prefix, label in (("", "Training"), ("val_", "Validation")):
            values = history[prefix + metric]
            ax.plot(range(1, len(values) + 1), values, marker="o", label=label)
        ax.set(xlabel="Epoch", ylabel=metric.capitalize(), title=f"Four-class CNN · {metric}")
        ax.legend()
        save_figure(fig, folder / f"{metric}.png")
    evaluate_cnn(model, names, folder)


if __name__ == "__main__":
    train()
