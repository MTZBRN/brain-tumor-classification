"""Extract 15 features from MRI slices and their supplied segmentation masks."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycoprops

if __package__:
    from .evaluate import ROOT, RESULTS, plt, save_figure, write_json
else:
    from evaluate import ROOT, RESULTS, plt, save_figure, write_json

DATA = ROOT / "data" / "raw" / "agyikepek_3_osztaly"
FEATURES = ROOT / "data" / "processed" / "features.csv"


def read_pair(img_path, mask_path):
    if not Path(mask_path).is_file():
        raise ValueError("missing mask")
    image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise ValueError("unreadable image or mask")
    if image.shape != mask.shape:
        raise ValueError("image and mask dimensions differ")
    region = mask > (0 if mask.max() <= 1 else 127)
    if not region.any():
        raise ValueError("empty mask")
    return image, region


def features(image, region, filename):
    try:
        _, suffix = Path(filename).stem.rsplit("_", 1)
        label = int(suffix)
    except ValueError as exc:
        raise ValueError("missing numeric class suffix") from exc
    binary = region.astype("uint8")
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hu = cv2.HuMoments(cv2.moments(binary, binaryImage=True)).ravel()
    pixels = image[region]
    valid = region[:, :-1] & region[:, 1:]
    if not valid.any():
        raise ValueError("no horizontal within-mask pair for GLCM")
    left = image[:, :-1][valid].astype(np.int32)
    right = image[:, 1:][valid]
    counts = np.bincount(left * 256 + right, minlength=256**2).reshape(256, 256)
    glcm = (counts + counts.T)[:, :, None, None]
    texture = {key: graycoprops(glcm, key)[0, 0]
               for key in ("contrast", "homogeneity", "energy", "correlation")}
    return dict(filename=filename, label=label, area=pixels.size,
                perimeter=sum(cv2.arcLength(c, True) for c in contours),
                mean_intensity=pixels.mean(), std_intensity=pixels.std(),
                **{f"hu_{i}": value for i, value in enumerate(hu, 1)}, **texture)


def extract_features(img_path, mask_path):
    try:
        return features(*read_pair(img_path, mask_path), Path(img_path).name)
    except (ValueError, cv2.error):
        return None


def process(data=DATA, output=FEATURES, folder=RESULTS / "traditional"):
    rows, skipped, examples = [], [], {}
    for path in sorted((data / "kepek").iterdir()):
        if not path.is_file():
            continue
        mask = data / "maskkep" / (path.stem + ".png")
        if not mask.is_file():
            mask = mask.with_suffix(".jpg")
        try:
            image, region = read_pair(path, mask)
            row = features(image, region, path.name)
        except (ValueError, cv2.error) as exc:
            skipped.append({"filename": path.name, "reason": str(exc)})
            continue
        rows.append(row)
        examples.setdefault(row["label"], (image, region, path.name))
    write_json(folder / "preprocessing.json", {"processed": len(rows), "skipped": skipped})
    print(f"Processed {len(rows)} images. Skipped {len(skipped)}. See {folder / 'preprocessing.json'}")
    if len(examples) != 3:
        raise ValueError("Expected three usable numeric classes. Inspect the preprocessing report.")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for axes_row, (label, (image, region, name)) in zip(axes, sorted(examples.items())):
        for ax, array, title in zip(axes_row, (image, region * 255, image * region),
                                    (f"Class {label} · {name}", "Supplied mask", "Tumor pixels")):
            ax.imshow(array, cmap="gray", vmin=0, vmax=255)
            ax.set_title(title)
            ax.axis("off")
    save_figure(fig, folder / "preprocessing_examples.png")


if __name__ == "__main__":
    process()
