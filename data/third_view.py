"""Third vertex of VT-FSL's geometric (volume) alignment: where it comes from.

Modes (--third-view):
  synthetic  VT-FSL's original class-level synthetic images: .pt caches
             {class_index: FloatTensor[shot, 3, 224, 224]} (already normalized).
  none       no third vertex: the volume is computed from (text, text-fused support)
             only, i.e. a 2-vector contrastive alignment - the baseline row.
  dir        images on disk under --third-view-dir, mirroring the dataset tree:
               per-image  <dir>/<split>/<class>/<image stem>_v<k>.png
                          (VAE reconstructions, caption-guided img2img variants, ...)
                          -> each SUPPORT image gets its own variant
               per-class  <dir>/<split>/<class>/<anything>.png
                          (e.g. text-to-image samples) -> `shot` random images per class
             The kind is detected per split (per-image if any *_v<k>.png matches a
             dataset image), or forced with --third-view-kind.

Third views are only ever requested for SUPPORT images; queries never use them.
"""
import os
import random
import re

_VARIANT_RE = re.compile(r"^(?P<stem>.+)_v(?P<k>\d+)$")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def index_dir(split_dir, dataset_rel_paths, kind="auto"):
    """Scan <dir>/<split>/ and match it to the dataset images.

    dataset_rel_paths: '<class>/<file>' for every image of the split (ImageFolder order).
    Returns (kind, per_image, per_class):
      per_image: {'<class>/<stem>': [variant paths sorted by k]}
      per_class: {'<class>': [image paths]}
    """
    per_image, per_class = {}, {}
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"third-view folder not found: {split_dir}")
    wanted = {os.path.splitext(p)[0] for p in dataset_rel_paths}
    for cls in sorted(os.listdir(split_dir)):
        cdir = os.path.join(split_dir, cls)
        if not os.path.isdir(cdir):
            continue
        for f in sorted(os.listdir(cdir)):
            if not f.lower().endswith(IMAGE_EXTS):
                continue
            path = os.path.join(cdir, f)
            per_class.setdefault(cls, []).append(path)
            m = _VARIANT_RE.match(os.path.splitext(f)[0])
            if m and f"{cls}/{m.group('stem')}" in wanted:
                per_image.setdefault(f"{cls}/{m.group('stem')}", []).append((int(m.group("k")), path))
    per_image = {k: [p for _, p in sorted(v)] for k, v in per_image.items()}
    if kind == "auto":
        kind = "per-image" if per_image else "per-class"
    if kind == "per-image" and not per_image:
        raise ValueError(f"no per-image variants (<stem>_v<k>.png) in {split_dir} match the dataset")
    if kind == "per-class" and not per_class:
        raise ValueError(f"no images in {split_dir}")
    return kind, per_image, per_class


def rel_paths(image_folder):
    """'<class>/<file>' for every sample of a torchvision ImageFolder."""
    out = []
    for path, _ in image_folder.samples:
        cls = os.path.basename(os.path.dirname(path))
        out.append(f"{cls}/{os.path.basename(path)}")
    return out


class ThirdViewSource:
    """Returns the third-view images for the support set of one episode."""

    def __init__(self, mode, image_folder, split, transform, train, args):
        self.mode, self.train, self.transform = mode, train, transform
        self.dataset = image_folder
        self.shot = args.shot
        self.rng = random.Random(args.seed + (0 if train else 1))
        self.kind = None
        if mode == "synthetic":
            import torch
            path = synthetic_cache_path(args, split)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"VT-FSL synthetic cache not found: {path}. Download it (README) or use "
                    "--third-view none / dir.")
            self.cache = torch.load(path, map_location="cpu")
        elif mode == "dir":
            self.rels = rel_paths(image_folder)
            split_dir = os.path.join(args.third_view_dir, split)
            self.kind, self.per_image, self.per_class = index_dir(split_dir, self.rels, args.third_view_kind)
            if self.kind == "per-image":
                n = sum(os.path.splitext(r)[0] in self.per_image for r in self.rels)
                print(f"third view [{split}]: per-image variants for {n}/{len(self.rels)} images "
                      f"from {split_dir}")
            else:
                print(f"third view [{split}]: per-class pools for {len(self.per_class)} classes from {split_dir}")
        elif mode != "none":
            raise ValueError(f"unknown --third-view {mode!r}")

    @property
    def enabled(self):
        return self.mode != "none"

    def _load(self, path):
        from PIL import Image
        return self.transform(Image.open(path).convert("RGB"))

    def support(self, support_indices, way):
        """support_indices: dataset indices of the support images, class-major
        (way x shot). Returns FloatTensor[way*shot, 3, H, W] aligned with them."""
        import torch
        if self.mode == "synthetic":
            # class-level cache keyed by the dataset class index (original VT-FSL)
            labels = [self.dataset.targets[i] for i in support_indices[::self.shot]]
            imgs = torch.cat([self.cache[int(c)] for c in labels], dim=0)
            return imgs.view(way * self.shot, *imgs.shape[-3:])
        if self.kind == "per-image":
            out = []
            for i in support_indices:
                key = os.path.splitext(self.rels[i])[0]
                variants = self.per_image.get(key)
                if not variants:
                    raise KeyError(f"no third-view variant for support image {self.rels[i]}")
                path = self.rng.choice(variants) if self.train else variants[0]
                out.append(self._load(path))
            return torch.stack(out)
        out = []                                            # per-class pools
        for i in support_indices[::self.shot]:
            cls = self.rels[i].split("/", 1)[0]
            pool = self.per_class.get(cls)
            if not pool:
                raise KeyError(f"no third-view images for class {cls!r}")
            picks = self.rng.sample(pool, self.shot) if len(pool) >= self.shot else \
                [self.rng.choice(pool) for _ in range(self.shot)]
            out.extend(self._load(p) for p in picks)
        return torch.stack(out)


class IndexedDataset:
    """Wraps a dataset so items are (image, label, index); the episode loop needs
    the indices to find each support image's own third view."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        img, label = self.dataset[i]
        return img, label, i


def synthetic_cache_path(args, split):
    """VT-FSL's released cache names; split in {'train', 'val', 'test'}."""
    folder, prefix = {"train": ("training", "train"), "val": ("valid", "val"),
                      "test": ("testing", "test")}[split_key(split)]
    return os.path.join(args.synthetic_root, folder, f"{prefix}_{args.dataset}_{args.shot}shot.pt")


def split_key(split):
    return {"base": "train", "train": "train", "val": "val", "novel": "test", "test": "test"}[split]
