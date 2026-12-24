"""Synthetic lumbar spines: labelled sagittal stacks with SPIDER class IDs.

Not anatomy, a test bed for numbering. Vertebrae look alike; the only absolute landmark
is a bright wedge below L5/S1 ("sacrum") that is visible near the midline and fades
laterally, so an off-midline slice can see every structure and still not know its number.
Arrays are [SI rows (0 = cranial), AP columns (0 = anterior)], as in the PNGs.
"""
import numpy as np

from levelfield.anatomy import CANAL_CLASS


def make_case(seed, size=96, slices=9, levels=(6, 8), arch=True):
    """Return images [slices, size, size] uint8 and labels [slices, size, size] uint8."""
    rng = np.random.default_rng(seed)
    count = int(rng.integers(levels[0], levels[1] + 1))
    caudal = size * rng.uniform(0.80, 0.93)                      # row of the L5/S1 disc
    pitch = size * rng.uniform(0.105, 0.125) * np.linspace(1.12, 0.88, count + 1)
    middle, bow = size * rng.uniform(0.36, 0.46), size * rng.uniform(-0.05, 0.05)
    tilt = rng.uniform(-0.35, -0.15) * np.linspace(1, -0.6, count + 1)
    scoliosis = rng.uniform(-0.25, 0.25)
    rows, cols = np.mgrid[:size, :size].astype(float)
    images, labels = [], []
    for index in range(slices):
        lateral = (index - (slices - 1) / 2) / ((slices - 1) / 2)
        label = np.zeros((size, size), np.uint8)
        width = size * 0.13 * np.sqrt(max(0.0, 1 - 0.75 * lateral ** 2))
        edge = caudal + scoliosis * lateral * pitch[0]
        centres = []
        for level in range(count):
            fraction = level / max(1, count - 1)
            ap = middle + bow * np.sin(np.pi * fraction)
            slope = tilt[level]
            disc, body = 0.26 * pitch[level], 0.74 * pitch[level]
            local = rows + slope * (cols - ap)
            across = np.abs(cols - ap) <= width
            label[across & (local <= edge) & (local > edge - disc)] = 11 + level
            label[across & (local <= edge - disc) & (local > edge - disc - body)] = 1 + level
            centres.append((edge - disc - body / 2, ap, slope))
            edge -= disc + body
        if abs(lateral) < 0.5:
            behind = middle + width + size * 0.05
            wave = bow * np.sin(np.pi * np.clip((caudal - rows) / (caudal - edge), 0, 1))
            label[(np.abs(cols - behind - wave) <= size * 0.035) & (rows > edge) & (rows < caudal + 4)
                  & (label == 0)] = CANAL_CLASS
        if arch and abs(lateral) < 0.9:
            for level, (row, ap, _) in enumerate(centres):       # spinous / articular process
                centre = (row + 0.45 * pitch[level], ap + width + size * 0.16)
                blob = ((rows - centre[0]) / (0.27 * pitch[level])) ** 2 + ((cols - centre[1]) / (size * 0.06)) ** 2
                label[(blob <= 1) & (label == 0)] = 1 + level
        tissue = np.zeros((size, size))
        tissue[(label >= 1) & (label <= 9)] = 110
        tissue[label == CANAL_CLASS] = 190
        tissue[label >= 11] = 60 + 30 * rng.random()
        sacrum = (rows + tilt[0] * (cols - middle) > caudal + 1) & (np.abs(cols - middle - 3) < width) & (label == 0)
        tissue[sacrum] = 230 * max(0.0, 1 - 1.4 * abs(lateral)) + 30
        noise = rng.normal(0, 14, (size, size))
        images.append(np.clip(tissue + 25 + noise, 0, 255).astype(np.uint8))
        labels.append(label)
    return np.stack(images), np.stack(labels)


def write_dataset(root, train=6, valid=2, test=1, size=96, slices=9, seed=0, **options):
    """Write <root>/slice_png_order and <root>/mha like the SPIDER conversion; returns the PNG root."""
    import SimpleITK as sitk
    from PIL import Image
    from levelfield.inference.predictor import legacy_gray8
    png, mha, case = root / "slice_png_order", root / "mha", 0
    for split, count in (("train", train), ("valid", valid), ("test", test)):
        for folder in ("image", "label"):
            (png / split / folder).mkdir(parents=True)
            (mha / split / folder).mkdir(parents=True)
        for _ in range(count):
            case += 1
            images, labels = make_case(seed * 1000 + case, size, slices, **options)
            for folder, array in (("image", images), ("label", labels)):
                volume = sitk.GetImageFromArray(np.moveaxis(array, 0, 2))
                volume.SetSpacing((4.4, 0.7, 0.7))
                volume.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, -1))      # rows run caudally
                sitk.WriteImage(volume, str(mha / split / folder / f"SPIDER_{case:03d}.mha"))
                for index, plane in enumerate(array):
                    stored = plane.astype(np.uint16) if folder == "label" else legacy_gray8(plane.T).T
                    Image.fromarray(stored).save(png / split / folder / f"SPIDER_{case:03d}_{index}_{slices}.png")
    return png
