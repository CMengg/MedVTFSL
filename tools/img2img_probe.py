"""Feasibility probe for caption-guided image-to-image third views (and the generator).

For each source image it makes variants with Stable Diffusion img2img (VAE encode ->
partial noise at `strength` -> denoise with a prompt -> VAE decode) and, as the
strength-0 reference, a plain VAE reconstruction. Prompt modes:
  caption    the image's own caption (from tools/caption_medgemma.py JSONL)
  empty      no prompt (unconditional denoising)
  classname  "<modality>, <class name>"  (label-aware: fine for SUPPORT images only)

Metrics per (mode, strength), with a frozen encoder (CLIP or your VT-FSL backbone):
  fidelity     mean cos(variant, its source)            too high (> ~0.97) = duplicate
  diversity    mean (1 - cos) between variants of one source (different seeds)
  class_acc    nearest-prototype accuracy of variants, prototypes from REAL images
               (source left out); compare with real_class_acc of the real images
  volume       VT-FSL's RBF volume of (class text, real image, variant) for matched
               pairs vs other-class text: margin ~0 => the loss has no signal
               (text from --class-texts, CLIP encoder only)

Two modes:
  probe     (default) a stratified sample, every mode x strength, report + image grids
  generate  (--all) every image of the split for ONE mode/strength -> third-view cache

Every config writes  <out>/variants/<mode>_s<strength>/<split>/<class>/<stem>_v<seed>.png,
which is directly usable as  train.py / test.py  --third-view dir --third-view-dir <that folder>.

  python tools/img2img_probe.py --data-root D:/Dataset/fsl --dataset DermaMNIST --split novel \
      --captions out/DermaMNIST_all_captions.jsonl --class-texts tools/class_texts/dermamnist.json \
      --out probe_out
"""
import argparse
import collections
import json
import os
import random
import re
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
PROMPT_MODES = ("caption", "empty", "classname")


# ── data ─────────────────────────────────────────────────────────────────────

def list_split(data_root, dataset, split):
    root = os.path.join(data_root, dataset, split)
    if not os.path.isdir(root):
        raise SystemExit(f"not found: {root} (expects <data-root>/<dataset>/<split>/<class>/)")
    items = []
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if os.path.isdir(cdir):
            items.extend((os.path.join(cdir, f), cls) for f in sorted(os.listdir(cdir))
                         if f.lower().endswith(IMAGE_EXTS))
    return items


def sample_per_class(items, n, seed):
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for it in items:
        by[it[1]].append(it)
    out = []
    for cls in sorted(by):
        out.extend(rng.sample(by[cls], min(n, len(by[cls]))))
    return out


def load_captions(path):
    """JSONL from caption_medgemma.py -> lookup by relative path and by file name."""
    caps = {}
    if not path:
        return caps
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r.get("valid", True) and r.get("caption"):
                    caps[r["file"].replace("\\", "/")] = r["caption"]
                    caps.setdefault(os.path.basename(r["file"]), r["caption"])
    return caps


def caption_for(path, caps, data_root, dataset):
    rel = os.path.relpath(path, os.path.join(data_root, dataset)).replace(os.sep, "/")
    for key in (rel, rel.split("/", 1)[-1], os.path.basename(path)):
        if key in caps:
            return caps[key]
    return None


def readable(cls):
    return re.sub(r"[_]+", " ", cls)


def build_prompt(mode, path, cls, caps, args):
    if mode == "empty":
        return ""
    if mode == "classname":
        return f"{args.modality}, {readable(cls)}"
    cap = caption_for(path, caps, args.data_root, args.dataset)
    if cap is None:
        raise KeyError(f"no caption for {path}; pass --captions or drop the 'caption' mode")
    return cap


def variant_path(out_root, mode, strength, split, cls, src_path, seed):
    stem = os.path.splitext(os.path.basename(src_path))[0]
    return os.path.join(out_root, "variants", config_name(mode, strength), split, cls, f"{stem}_v{seed}.png")


def config_name(mode, strength):
    return "vae_recon" if mode == "vae" else f"{mode}_s{strength:.2f}"


# ── metrics (numpy; tested without a GPU) ────────────────────────────────────

def l2n(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def fidelity(src_feat, var_feats):
    """mean cos(variant, source); var_feats: (n_seeds, D)."""
    return float((l2n(var_feats) @ l2n(src_feat)).mean())


def diversity(var_feats):
    v = l2n(var_feats)
    if len(v) < 2:
        return float("nan")
    sims = v @ v.T
    iu = np.triu_indices(len(v), 1)
    return float((1 - sims[iu]).mean())


def class_consistency(real_feats, real_labels, query_feats, query_src_idx):
    """Nearest-prototype accuracy; prototypes from real images with the source image
    of each query left out (so a variant cannot match its own source)."""
    real = l2n(real_feats)
    labels = np.asarray(real_labels)
    classes = sorted(set(real_labels))
    correct = []
    for q, si in zip(l2n(query_feats), query_src_idx):
        protos = []
        for c in classes:
            mask = (labels == c)
            mask[si] = False if labels[si] == c else mask[si]
            protos.append(real[mask].mean(0) if mask.any() else np.zeros(real.shape[1]))
        pred = classes[int(np.argmax(l2n(np.stack(protos)) @ q))]
        correct.append(pred == labels[si])
    return float(np.mean(correct)) if correct else float("nan")


def rbf_volume(vectors, sigma=0.5):
    """VT-FSL's volume: sqrt(det(Gram)) with an RBF kernel on L2-normalized vectors."""
    v = l2n(np.stack(vectors))
    d2 = ((v[:, None] - v[None]) ** 2).sum(-1)
    g = np.exp(-d2 / (2 * sigma ** 2))
    return float(np.sqrt(max(np.linalg.det(g), 1e-8)))


def volume_margin(text_by_class, real_feats, real_labels, var_feats, src_idx):
    """Mean volume of (own-class text, real, variant) vs (other-class text, real, variant).
    margin = mismatched - matched; ~0 means the alignment loss cannot tell them apart."""
    matched, mismatched = [], []
    for v, si in zip(var_feats, src_idx):
        cls = real_labels[si]
        matched.append(rbf_volume([text_by_class[cls], real_feats[si], v]))
        for other, t in text_by_class.items():
            if other != cls:
                mismatched.append(rbf_volume([t, real_feats[si], v]))
    if not matched or not mismatched:
        return {}
    m, mm = float(np.mean(matched)), float(np.mean(mismatched))
    return {"volume_matched": m, "volume_mismatched": mm, "volume_margin": mm - m,
            "collapsed_share": float(np.mean(np.array(matched + mismatched) < 0.05))}


def summarize(config_rows, real_feats, real_labels, text_by_class):
    """config_rows: list of (src_idx, var_feats[n_seeds, D]) for one config."""
    fid = [fidelity(real_feats[si], vf) for si, vf in config_rows]
    div = [diversity(vf) for si, vf in config_rows]
    q_feats = np.concatenate([vf for _, vf in config_rows])
    q_src = [si for si, vf in config_rows for _ in range(len(vf))]
    out = {
        "n_sources": len(config_rows), "n_variants": len(q_src),
        "fidelity": float(np.mean(fid)),
        "diversity": float(np.nanmean(div)) if not all(np.isnan(div)) else float("nan"),
        "class_acc": class_consistency(real_feats, real_labels, q_feats, q_src),
    }
    if text_by_class:
        out.update(volume_margin(text_by_class, real_feats, real_labels, q_feats, q_src))
    return out


# ── models (lazy imports) ────────────────────────────────────────────────────

class Encoder:
    def __init__(self, kind, ckpt=None, clip_id="openai/clip-vit-base-patch16", device="cuda"):
        import torch
        self.torch, self.kind, self.device = torch, kind, device
        if kind == "clip":
            from transformers import CLIPModel, CLIPProcessor
            self.model = CLIPModel.from_pretrained(clip_id).to(device).eval()
            self.proc = CLIPProcessor.from_pretrained(clip_id)
        elif kind == "vtfsl":
            sys.path.insert(0, BASE_DIR)
            import utils
            from model.visformer import visformer_tiny
            sd = torch.load(ckpt, map_location="cpu")["state_dict"]
            n_head = sd["head.weight"].shape[0] if "head.weight" in sd else 64
            self.model = visformer_tiny(num_classes=n_head)
            self.model.load_state_dict(sd, strict=False)
            self.model = self.model.to(device).eval()
            self.tf = utils.transform_val_224
        else:
            raise SystemExit(f"unknown encoder {kind!r}")

    def images(self, pil_list):
        torch = self.torch
        with torch.no_grad():
            if self.kind == "clip":
                inp = self.proc(images=pil_list, return_tensors="pt").to(self.device)
                f = self.model.get_image_features(**inp)
            else:
                x = torch.stack([self.tf(im) for im in pil_list]).to(self.device)
                f = self.model(x)[1]
        return f.float().cpu().numpy()

    def texts(self, sentences):
        if self.kind != "clip":
            return None
        torch = self.torch
        with torch.no_grad():
            inp = self.proc(text=sentences, padding=True, truncation=True, return_tensors="pt").to(self.device)
            return self.model.get_text_features(**inp).float().mean(0).cpu().numpy()


class Generator:
    def __init__(self, model_id, device, steps, guidance, size):
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline
        self.torch, self.device, self.steps, self.guidance, self.size = torch, device, steps, guidance, size
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(model_id, torch_dtype=dtype).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        if hasattr(self.pipe, "safety_checker"):
            self.pipe.safety_checker = None  # medical images trip it; outputs are inspected by the probe

    def img2img(self, image, prompt, strength, seeds):
        torch = self.torch
        src = image.convert("RGB").resize((self.size, self.size), resample=3)
        gens = [torch.Generator(self.device).manual_seed(int(s)) for s in seeds]
        out = self.pipe(prompt=[prompt] * len(seeds), image=[src] * len(seeds), strength=strength,
                        num_inference_steps=self.steps,
                        guidance_scale=self.guidance if prompt else 1.0, generator=gens).images
        return [im.resize(image.size, resample=3) for im in out]

    def vae_recon(self, image):
        torch = self.torch
        import numpy as np_
        pipe = self.pipe
        src = image.convert("RGB").resize((self.size, self.size), resample=3)
        x = torch.from_numpy(np_.asarray(src, dtype=np_.float32) / 127.5 - 1).permute(2, 0, 1)[None]
        x = x.to(self.device, dtype=pipe.vae.dtype)
        with torch.no_grad():
            lat = pipe.vae.encode(x).latent_dist.mode()
            y = pipe.vae.decode(lat).sample
        y = ((y[0].float().clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).cpu().numpy().astype("uint8")
        from PIL import Image
        return Image.fromarray(y).resize(image.size, resample=3)


def save_grid(rows, path, cell=112):
    """rows: list of [PIL images] (source first)."""
    from PIL import Image
    if not rows:
        return
    w = max(len(r) for r in rows)
    grid = Image.new("RGB", (w * cell, len(rows) * cell), (255, 255, 255))
    for y, r in enumerate(rows):
        for x, im in enumerate(r):
            grid.paste(im.convert("RGB").resize((cell, cell)), (x * cell, y * cell))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    grid.save(path)


# ── main ─────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="novel", help="base / val / novel")
    p.add_argument("--out", default="probe_out")
    p.add_argument("--captions", default=None, help="caption JSONL from tools/caption_medgemma.py")
    p.add_argument("--class-texts", default=None, help="class texts JSON (volume check; CLIP encoder)")
    p.add_argument("--modality", default="dermoscopy image of a skin lesion", help="used by 'classname' prompts")
    p.add_argument("--modes", default="caption,empty,classname")
    p.add_argument("--strengths", default="0.2,0.4,0.6,0.8")
    p.add_argument("--no-vae-recon", action="store_true", help="skip the strength-0 VAE reconstruction")
    p.add_argument("--seeds", type=int, default=2, help="variants per image and config")
    p.add_argument("--per-class", type=int, default=15, help="probe: source images per class")
    p.add_argument("--all", action="store_true", help="generate mode: every image, one mode + strength")
    p.add_argument("--sd-model", default="stable-diffusion-v1-5/stable-diffusion-v1-5",
                   help="diffusers img2img checkpoint (ideally one adapted to your modality)")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--size", type=int, default=512, help="generation resolution")
    p.add_argument("--encoder", default="clip", choices=["clip", "vtfsl"])
    p.add_argument("--encoder-ckpt", default=None, help="VT-FSL checkpoint for --encoder vtfsl")
    p.add_argument("--grid-rows", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    args.modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in args.modes if m not in PROMPT_MODES]
    if bad:
        p.error(f"unknown modes {bad}; choose from {PROMPT_MODES}")
    args.strengths = [float(s) for s in args.strengths.split(",")]
    if any(not 0 < s <= 1 for s in args.strengths):
        p.error("strengths must be in (0, 1]")
    if args.all and (len(args.modes) != 1 or len(args.strengths) != 1):
        p.error("--all generates one config: pass exactly one --modes and one --strengths")
    if args.encoder == "vtfsl" and not args.encoder_ckpt:
        p.error("--encoder vtfsl needs --encoder-ckpt")
    return args


def configs(args):
    out = [] if (args.no_vae_recon or args.all) else [("vae", 0.0)]
    return out + [(m, s) for m in args.modes for s in args.strengths]


def main(argv=None):
    args = parse_args(argv)
    from PIL import Image
    items = list_split(args.data_root, args.dataset, args.split)
    sources = items if args.all else sample_per_class(items, args.per_class, args.seed)
    caps = load_captions(args.captions)
    if "caption" in args.modes:
        missing = [p for p, c in sources if caption_for(p, caps, args.data_root, args.dataset) is None]
        if missing:
            raise SystemExit(f"{len(missing)} of {len(sources)} images have no caption "
                             f"(e.g. {missing[0]}); caption them first or drop the 'caption' mode")
    seeds = [args.seed * 1000 + i for i in range(args.seeds)]
    cfgs = configs(args)
    print(f"{len(sources)} source images x {len(cfgs)} configs x {args.seeds} seeds "
          f"= {len(sources) * len(cfgs) * args.seeds} generations", flush=True)

    gen = Generator(args.sd_model, args.device, args.steps, args.guidance, args.size)
    enc = None if args.all else Encoder(args.encoder, args.encoder_ckpt, device=args.device)

    from tqdm import tqdm
    labels = [c for _, c in sources]
    real_pils = [Image.open(p).convert("RGB") for p, _ in sources]
    real_feats = enc.images(real_pils) if enc else None
    per_cfg = collections.defaultdict(list)
    grids = collections.defaultdict(list)
    for si, ((path, cls), src) in enumerate(tqdm(list(zip(sources, real_pils)), unit="img")):
        for mode, strength in cfgs:
            out_paths = [variant_path(args.out, mode, strength, args.split, cls, path, s) for s in seeds]
            if all(os.path.exists(p) for p in out_paths):
                variants = [Image.open(p).convert("RGB") for p in out_paths]
            elif mode == "vae":
                variants = [gen.vae_recon(src)] * len(seeds)
            else:
                prompt = build_prompt(mode, path, cls, caps, args)
                variants = gen.img2img(src, prompt, strength, seeds)
            for im, p in zip(variants, out_paths):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                if not os.path.exists(p):
                    im.save(p)
            if enc:
                per_cfg[(mode, strength)].append((si, enc.images(variants)))
                if len(grids[(mode, strength)]) < args.grid_rows:
                    grids[(mode, strength)].append([src] + variants)

    if args.all:
        mode, strength = cfgs[0]
        print(f"Done. Third-view folder: {os.path.join(args.out, 'variants', config_name(mode, strength))}")
        return

    text_by_class = {}
    if args.class_texts:
        with open(args.class_texts, encoding="utf-8") as fh:
            texts = {k: v for k, v in json.load(fh).items() if not k.startswith("_")}
        for cls in sorted(set(labels)):
            if cls in texts and enc.kind == "clip":
                text_by_class[cls] = enc.texts(texts[cls] if isinstance(texts[cls], list) else [texts[cls]])
    real_acc = class_consistency(real_feats, labels, real_feats, list(range(len(sources))))
    report = {"dataset": args.dataset, "split": args.split, "encoder": args.encoder,
              "sd_model": args.sd_model, "n_sources": len(sources), "seeds": args.seeds,
              "real_class_acc": real_acc, "configs": {}}
    for (mode, strength), rows in per_cfg.items():
        report["configs"][config_name(mode, strength)] = summarize(rows, real_feats, labels, text_by_class)
        save_grid(grids[(mode, strength)],
                  os.path.join(args.out, "grids", f"{config_name(mode, strength)}.png"))
    with open(os.path.join(args.out, "probe_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print_table(report)


def print_table(report):
    print(f"\nreal images: nearest-prototype class accuracy {report['real_class_acc']:.3f}")
    cols = ["fidelity", "diversity", "class_acc", "volume_margin", "collapsed_share"]
    print("config".ljust(20) + "".join(c.rjust(16) for c in cols))
    for name, m in sorted(report["configs"].items()):
        print(name.ljust(20) + "".join(
            (f"{m[c]:16.3f}" if isinstance(m.get(c), float) else "-".rjust(16)) for c in cols))
    print("\nRead it as: fidelity < ~0.97 (not a duplicate), diversity > 0, class_acc close to "
          "real_class_acc, volume_margin clearly > 0. Look at grids/*.png before trusting numbers.")


if __name__ == "__main__":
    main()
