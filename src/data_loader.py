"""Deterministic file partitions for the four-class image task."""
from collections import defaultdict
from hashlib import sha256
from random import Random

SEED = 42


def inventory(directory, names):
    if sorted(p.name for p in directory.iterdir() if p.is_dir()) != names:
        raise ValueError(f"Class folders in {directory} disagree with training class order")
    records = []
    for label, name in enumerate(names):
        paths = sorted(p for p in (directory / name).rglob("*")
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".gif"})
        if not paths:
            raise ValueError(f"Empty class folder: {name}")
        for path in paths:
            records.append((str(path), label, sha256(path.read_bytes()).hexdigest()))
    return records


def split_training(records):
    groups = defaultdict(list)
    for record in records:
        groups[record[2]].append(record)
    blocks = list(groups.values())
    Random(SEED).shuffle(blocks)
    available = len(records) // 5
    training, validation = [], []
    for block in blocks:
        if len(block) <= available:
            validation.extend(block)
            available -= len(block)
        else:
            training.extend(block)
    if available or {r[1] for r in validation} != {r[1] for r in training}:
        raise ValueError("Cannot reserve 20% with whole duplicate groups and coverage of all classes")
    return training, validation


def held_out(records, training_hashes):
    seen = set()
    kept = []
    overlap = repeated = 0
    for record in records:
        digest = record[2]
        if digest in training_hashes:
            overlap += 1
        elif digest in seen:
            repeated += 1
        else:
            kept.append(record)
            seen.add(digest)
    return kept, dict(supplied=len(records), overlaps_with_original_training=overlap,
                      repeated_within_remaining_test=repeated, evaluated=len(kept))


def dataset(records, shuffle=False):
    import tensorflow as tf

    paths, labels, _ = zip(*records)
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if shuffle:
        ds = ds.shuffle(len(records), seed=SEED)

    def decode(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, (128, 128)), label

    return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
