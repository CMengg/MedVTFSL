"""Build VT-FSL's class-text file (./semantic/<Dataset>_semantic_clip_cot.pth).

Format (matches the released files): {"semantic_feature": {class_folder_name: FloatTensor[512]}},
one UNNORMALIZED text embedding per class (released vectors have L2 norm ~7-9, i.e. raw
CLIP text projections). Several sentences per class are averaged.

  python tools/build_semantic.py --texts tools/class_texts/dermamnist.json \
      --out semantic/DermaMNIST_semantic_clip_cot.pth --check-root D:/Dataset/fsl/DermaMNIST

Encoders (both give 512-d vectors, which VT-FSL's --semantic-size expects):
  --encoder clip       transformers CLIP, default openai/clip-vit-base-patch16
  --encoder biomedclip open_clip hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
Use the same encoder for every dataset you compare.
"""
import argparse
import json
import os


def load_texts(path):
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    texts = {k: ([v] if isinstance(v, str) else list(v)) for k, v in raw.items() if not k.startswith("_")}
    empty = [k for k, v in texts.items() if not v]
    if empty:
        raise SystemExit(f"classes without text: {empty}")
    return texts


def class_folders(root):
    out = set()
    for split in sorted(os.listdir(root)):
        d = os.path.join(root, split)
        if os.path.isdir(d):
            out.update(c for c in os.listdir(d) if os.path.isdir(os.path.join(d, c)))
    return out


def encode(texts, encoder, model_id):
    import torch
    feats = {}
    if encoder == "clip":
        from transformers import CLIPModel, CLIPTokenizer
        tok = CLIPTokenizer.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id).eval()
        with torch.no_grad():
            for name, sents in texts.items():
                inp = tok(sents, padding=True, truncation=True, max_length=77, return_tensors="pt")
                feats[name] = model.get_text_features(**inp).float().mean(0)
    elif encoder == "biomedclip":
        import open_clip
        model, _ = open_clip.create_model_from_pretrained(model_id)
        tok = open_clip.get_tokenizer(model_id)
        model.eval()
        with torch.no_grad():
            for name, sents in texts.items():
                feats[name] = model.encode_text(tok(sents, context_length=256)).float().mean(0)
    else:
        raise SystemExit(f"unknown encoder {encoder!r}")
    return feats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--texts", required=True, help="JSON: class folder name -> sentence or list of sentences")
    p.add_argument("--out", required=True)
    p.add_argument("--encoder", default="clip", choices=["clip", "biomedclip"])
    p.add_argument("--model-id", default=None)
    p.add_argument("--check-root", default=None,
                   help="few-shot dataset root (<root>/<split>/<class>/); every class folder must have text")
    args = p.parse_args(argv)

    texts = load_texts(args.texts)
    if args.check_root:
        missing = sorted(class_folders(args.check_root) - set(texts))
        if missing:
            raise SystemExit(f"class folders without text in {args.texts}: {missing}")
    model_id = args.model_id or {
        "clip": "openai/clip-vit-base-patch16",
        "biomedclip": "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"}[args.encoder]

    import torch
    feats = encode(texts, args.encoder, model_id)
    dims = {v.shape[-1] for v in feats.values()}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"semantic_feature": feats,
                "meta": {"encoder": args.encoder, "model_id": model_id, "texts": os.path.basename(args.texts)}},
               args.out)
    norms = [float(v.norm()) for v in feats.values()]
    print(f"Saved {len(feats)} class vectors (dim {dims}) to {args.out}; "
          f"L2 norms {min(norms):.2f}-{max(norms):.2f}")


if __name__ == "__main__":
    main()
