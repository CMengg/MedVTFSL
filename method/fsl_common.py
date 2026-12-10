"""Shared setup for train.py / test.py: data, class texts, model, episode slicing."""
import os

import torch
from torchvision.datasets import ImageFolder

import utils
from model.visformer import visformer_tiny

CIFAR_LIKE = {"CIFAR-FS", "FC100"}


def add_common_args(parser):
    parser.add_argument("--data-root", default="/dataset",
                        help="folder containing <dataset>/base|val|novel/<class>/ (was hard-coded /dataset)")
    parser.add_argument("--semantic", default=None,
                        help="class-text file (default ./semantic/<dataset>_semantic_clip_cot.pth)")
    parser.add_argument("--third-view", default="synthetic", choices=["synthetic", "none", "dir"],
                        help="third vertex of the volume alignment: VT-FSL synthetic cache, none "
                             "(2-vector baseline), or an image folder (--third-view-dir)")
    parser.add_argument("--third-view-dir", default=None,
                        help="root with <split>/<class>/ images: per-image <stem>_v<k>.png or per-class pools")
    parser.add_argument("--third-view-kind", default="auto", choices=["auto", "per-image", "per-class"])
    parser.add_argument("--synthetic-root", default="data",
                        help="root of VT-FSL's synthetic caches (training/ valid/ testing/)")


def check_args(args):
    if args.backbone not in ("visformer", "visformer-t"):
        raise ValueError(f"unknown backbone: {args.backbone}")
    if args.third_view == "dir" and not args.third_view_dir:
        raise ValueError("--third-view dir needs --third-view-dir")


def transforms_for(dataset):
    if dataset in CIFAR_LIKE:
        return utils.transform_train_224_cifar, utils.transform_val_224_cifar
    return utils.transform_train_224, utils.transform_val_224


def image_folder(args, split, transform):
    path = os.path.join(args.data_root, args.dataset, split)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"dataset split not found: {path} (check --data-root / --dataset)")
    return ImageFolder(path, transform=transform)


def class_names(dataset_name, folder):
    """Dataset class index -> key in the class-text file (folder name, with the
    original VT-FSL special cases for CUB and Dogs)."""
    out = {}
    for name, idx in folder.class_to_idx.items():
        if dataset_name == "FG-CUB":
            name = name.split(".", 1)[-1]
        elif dataset_name == "FG-Dogs":
            name = name.split("-", 1)[-1]
        out[idx] = name
    return out


def load_semantic(args, *name_maps):
    path = args.semantic or f"./semantic/{args.dataset}_semantic_clip_cot.pth"
    sem = torch.load(path, map_location="cpu")["semantic_feature"]
    sem = {k: v.float() for k, v in sem.items()}
    missing = sorted({n for m in name_maps for n in m.values()} - set(sem))
    if missing:
        raise KeyError(f"{path} has no text for classes {missing}. Build it with tools/build_semantic.py")
    dims = {v.shape[-1] for v in sem.values()}
    if dims != {args.semantic_size}:
        raise ValueError(f"{path}: text dim {dims} != --semantic-size {args.semantic_size}")
    return sem


def build_model(args, num_classes):
    model = visformer_tiny(num_classes=num_classes)
    text_dim, feature_dim = args.semantic_size, args.feat_size
    if 2 <= args.stage < 3:
        feature_dim = 192
    model.t2i = torch.nn.Linear(text_dim, feature_dim, bias=False)
    model.t2i2 = torch.nn.Linear(text_dim, feature_dim, bias=False)
    model.se_block = torch.nn.Sequential(torch.nn.Linear(feature_dim * 2, feature_dim, bias=True),
                                         torch.nn.Sigmoid(),
                                         torch.nn.Linear(feature_dim, feature_dim),
                                         torch.nn.Sigmoid())
    return model


def split_episode(images, labels, indices, way, shot, query):
    """Class-major episode -> support/query tensors, support labels and indices."""
    n = shot + query
    images = images.view(way, n, *images.shape[1:])
    sup = images[:, :shot].reshape(way * shot, *images.shape[2:])
    que = images[:, shot:].reshape(way * query, *images.shape[2:])
    sup_labels = labels.view(way, n)[:, :shot].reshape(-1)
    sup_indices = indices.view(way, n)[:, :shot].reshape(-1).tolist()
    return sup, que, sup_labels, sup_indices


def text_features(sem, names, labels, device):
    return torch.stack([sem[names[int(l)]] for l in labels]).to(device)


def prototypes(model, sup, sup_text, third, way, shot, args):
    """Returns (gen_proto, support_proto or None).
    gen_proto: text-fused support prototype. support_proto: mean of real support and
    third-view features (VT-FSL's second branch), None when there is no third view."""
    _, gen = model.fusion(sup, sup_text, args)
    gen = gen.view(way, shot, -1).mean(dim=1)
    if third is None:
        return gen, None
    merged = torch.cat([sup.view(way, shot, *sup.shape[1:]),
                        third.view(way, shot, *third.shape[1:])], dim=1)
    _, feats = model(merged.view(way * 2 * shot, *sup.shape[1:]))
    return gen, feats.view(way, 2 * shot, -1).mean(dim=1)
