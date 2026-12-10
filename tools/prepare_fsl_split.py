"""Build a class-disjoint few-shot split (base / val / novel) from a MedMNIST export.

VT-FSL reads ImageFolder trees:  <out>/<name>/base/<class>/*.png, .../val/..., .../novel/...
This script creates that tree from MedMNIST-style files <split><index>_<label>.png.
All source splits (train/val/test files) of a class go to that class's few-shot split,
because few-shot splits are by CLASS, not by image.

Example (DermaMNIST, 3 base / 2 val / 2 novel classes - put YOUR class ids here):
  python tools/prepare_fsl_split.py --src D:/Dataset/medmnist/dermamnist_224 \
      --out D:/Dataset/fsl --name DermaMNIST --preset dermamnist \
      --base 5,4,2 --val 1,0 --novel 3,6

Class folders get readable names (e.g. melanocytic_nevi). Those folder names are the
keys of the class-text file built by tools/build_semantic.py.
"""
import argparse
import collections
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caption_medgemma import load_presets, parse_filename  # noqa: E402


def folder_name(label_id, names):
    name = names.get(str(label_id), f"class_{label_id}")
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def parse_ids(s):
    return [int(x) for x in s.split(",") if x.strip()] if s else []


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="MedMNIST export folder (<split><index>_<label>.png)")
    p.add_argument("--out", required=True, help="output root; the tree goes to <out>/<name>/")
    p.add_argument("--name", required=True, help="dataset name used by VT-FSL (--dataset), e.g. DermaMNIST")
    p.add_argument("--preset", default=None, help="caption preset with class names, e.g. dermamnist")
    p.add_argument("--label-names", default=None, help="JSON id -> class name (instead of --preset)")
    p.add_argument("--base", required=True, help="comma-separated label ids for base (training) classes")
    p.add_argument("--val", required=True, help="label ids for validation classes")
    p.add_argument("--novel", required=True, help="label ids for novel (test) classes")
    p.add_argument("--mode", default="copy", choices=["copy", "hardlink", "symlink"])
    p.add_argument("--min-per-class", type=int, default=20,
                   help="warn if a class has fewer images (shot + queries per episode)")
    args = p.parse_args(argv)

    names = {}
    if args.preset:
        names = load_presets()[args.preset].get("label_names", {})
    if args.label_names:
        with open(args.label_names, encoding="utf-8") as fh:
            names.update({str(k): str(v) for k, v in json.load(fh).items()})

    split_of = {}
    for split in ("base", "val", "novel"):
        for lid in parse_ids(getattr(args, split)):
            if lid in split_of:
                raise SystemExit(f"class {lid} is in both {split_of[lid]} and {split}")
            split_of[lid] = split

    root = os.path.join(args.out, args.name)
    counts = collections.Counter()
    unused = collections.Counter()
    for f in sorted(os.listdir(args.src)):
        parsed = parse_filename(f)
        if not parsed:
            continue
        lid = parsed[2]
        split = split_of.get(lid)
        if split is None:
            unused[lid] += 1
            continue
        dst_dir = os.path.join(root, split, folder_name(lid, names))
        os.makedirs(dst_dir, exist_ok=True)
        src, dst = os.path.join(args.src, f), os.path.join(dst_dir, f)
        if not os.path.exists(dst):
            {"copy": shutil.copy2, "hardlink": os.link, "symlink": os.symlink}[args.mode](src, dst)
        counts[(split, lid)] += 1

    if not counts:
        raise SystemExit(f"No MedMNIST-named images found in {args.src!r}")
    print(f"Few-shot split written to {root}")
    for split in ("base", "val", "novel"):
        ids = [l for (s, l) in counts if s == split]
        print(f"  {split:5s}: " + ", ".join(f"{folder_name(l, names)} ({counts[(split, l)]})" for l in sorted(ids)))
        for l in ids:
            if counts[(split, l)] < args.min_per_class:
                print(f"  WARNING: {folder_name(l, names)} has only {counts[(split, l)]} images")
        missing = [l for l in parse_ids(getattr(args, split)) if (split, l) not in counts]
        if missing:
            print(f"  WARNING: no images found for {split} class ids {missing}")
    if unused:
        print(f"  not assigned to any split (skipped): {dict(unused)}")
    with open(os.path.join(root, "split.json"), "w", encoding="utf-8") as fh:
        json.dump({s: {folder_name(l, names): counts[(s, l)] for (ss, l) in counts if ss == s}
                   for s in ("base", "val", "novel")}, fh, indent=2)


if __name__ == "__main__":
    main()
