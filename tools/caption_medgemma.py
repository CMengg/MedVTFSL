"""Label-free, image-grounded structured captioning of MedMNIST images with MedGemma.

Fixes relative to the earlier train_medgemma.py:
  * Images are actually encoded: inputs are built with the processor (text + images),
    and every batch is checked for pixel_values and image tokens. The old code ran the
    plain tokenizer, so the model generated text-only.
  * The prompt is identical for every image and never contains the class label or a
    label-dependent class list (both earlier prompt versions leaked the label).
    A guard asserts that no label name appears in the prompt.
  * Structured JSON output over a fixed attribute schema, validated and normalised,
    then rendered into one fixed sentence template (stable input for a text encoder).
  * Greedy decoding (reproducible); sampling is used only to retry invalid JSON.
  * No hard-coded token: authenticate with `huggingface-cli login` or HF_TOKEN.
  * Resumable output; labels are stored as metadata only.

Filenames are expected as <split><index>_<label>.png, e.g. train123_5.png.

Usage
-----
  # 1) Check the prompt and parsing without loading the model
  python tools/caption_medgemma.py --image-path D:/Dataset/medmnist/dermamnist_224 --dry-run

  # 2) Sanity check: does the output actually depend on the image?
  python tools/caption_medgemma.py --image-path ... --sanity-check 30

  # 3) Caption a split (repeat for val/test; prompts never use labels)
  python tools/caption_medgemma.py --image-path ... --split train --output-dir out
"""
import argparse
import collections
import json
import os
import random
import re
import sys

from PIL import Image

# ── Attribute schemas ────────────────────────────────────────────────────────
# Every schema has `target_visible` so a blank/black image has a correct answer
# ("no"). Values are closed vocabularies so outputs are comparable across images.
# Schema text must not contain any class-label name (checked at runtime).

SCHEMAS = {
    "dermamnist": {
        "modality": "dermoscopy image of a skin lesion",
        "labels": {
            0: "actinic keratoses and intraepithelial carcinoma",
            1: "basal cell carcinoma",
            2: "benign keratosis-like lesions",
            3: "dermatofibroma",
            4: "melanoma",
            5: "melanocytic nevi",
            6: "vascular lesions",
        },
        # v2 after the first sanity run (30 images): the 3-way symmetry field was
        # "asymmetric in two axes" 59/60 times -> replaced by a yes/no mirror question;
        # streaks, veil, scale, milia, lacunae were ~always "absent" -> merged into one
        # list; options are ordered benign -> malignant to reduce the pull towards
        # "irregular"/"atypical".
        # v3 after the second sanity run (same 30 images): the yes/no symmetry question
        # was "not assessable" 48/60 and never "yes" -> dropped; the model put
        # "red-purple lacunae" under vessels on vascular lesions -> moved there;
        # "irregular" network -> "atypical"; "not assessable" on present/absent
        # fields is recorded as unknown instead of invalidating the answer.
        "fields": collections.OrderedDict([
            ("target_visible", ["yes", "no"]),
            ("colors", ["list", "skin-colored", "light brown", "dark brown", "black",
                        "blue-gray", "red", "pink", "purple", "white", "yellow"]),
            ("border", ["regular", "ill-defined", "irregular", "not assessable"]),
            ("pigment_network", ["absent", "typical", "atypical"]),
            ("dots_globules", ["absent", "regular", "irregular"]),
            ("regression_structures", ["absent", "present"]),
            ("vessels", ["absent", "dotted", "comma", "hairpin", "arborizing",
                         "polymorphous", "red-purple lacunae", "other"]),
            ("other_structures", ["list", "streaks", "blue-white veil", "scale or keratin",
                                  "milia-like cysts"]),
        ]),
        "field_notes": {
            "border": "regular = smooth, sharp outline; ill-defined = fades into the skin; "
                      "irregular = notched or jagged outline",
            "vessels": "red-purple lacunae = round red-purple blood-filled spaces",
            "other_structures": "list only structures you clearly see; [] if none",
        },
        # Words the model uses that are not in the vocabulary.
        "synonyms": {
            "colors": {"brown": "light brown", "tan": "light brown", "grey": "blue-gray",
                       "gray": "blue-gray", "blue": "blue-gray", "flesh-colored": "skin-colored",
                       "flesh": "skin-colored"},
            "pigment_network": {"irregular": "atypical", "regular": "typical"},
            "vessels": {"lacunae": "red-purple lacunae", "red lacunae": "red-purple lacunae"},
        },
    },
    "pathmnist": {
        "modality": "H&E-stained colorectal histology image patch",
        "labels": {
            0: "adipose", 1: "background", 2: "debris", 3: "lymphocytes",
            4: "mucus", 5: "smooth muscle", 6: "normal colon mucosa",
            7: "cancer-associated stroma", 8: "colorectal adenocarcinoma epithelium",
        },
        "fields": collections.OrderedDict([
            ("target_visible", ["yes", "no"]),
            ("nuclear_density", ["none", "sparse", "moderate", "dense"]),
            ("nuclear_shape", ["not visible", "small round", "elongated spindle",
                               "large pleomorphic", "mixed"]),
            ("architecture", ["glandular", "solid sheet", "fibrillar bundles",
                              "large empty vacuoles", "amorphous", "no tissue"]),
            ("staining", ["pale", "mostly eosinophilic", "mostly basophilic", "mixed"]),
            ("extracellular_material", ["absent", "pale blue-gray amorphous",
                                        "fragmented necrotic", "collagen fibers"]),
            ("gland_formation", ["absent", "regular", "irregular"]),
        ]),
    },
    "organamnist": {
        "modality": "axial abdominal CT slice (grayscale)",
        "labels": {
            0: "bladder", 1: "femur-left", 2: "femur-right", 3: "heart",
            4: "kidney-left", 5: "kidney-right", 6: "liver", 7: "lung-left",
            8: "lung-right", 9: "pancreas", 10: "spleen",
        },
        "fields": collections.OrderedDict([
            ("target_visible", ["yes", "no"]),
            ("position_in_image", ["left", "right", "center", "not assessable"]),
            ("shape", ["round or oval", "elongated", "crescent", "lobulated",
                       "irregular", "not assessable"]),
            ("margins", ["smooth", "lobulated", "ill-defined", "not assessable"]),
            ("attenuation", ["air-like dark", "fluid-like", "soft tissue",
                             "bright bone-like", "mixed"]),
            ("internal_texture", ["homogeneous", "heterogeneous", "contains air",
                                  "contains bright cortex"]),
        ]),
    },
}

SYSTEM_PROMPT = (
    "You are a careful medical image annotator. You report only what is visible in "
    "the image, using exactly the allowed values. You never guess a diagnosis."
)


def build_prompt(schema):
    # Allowed values are written with JSON double quotes (json.dumps), and the
    # template is itself valid JSON, so the model has nothing invalid to imitate.
    rules, template = [], []
    notes = schema.get("field_notes", {})
    for key, allowed in schema["fields"].items():
        note = f" ({notes[key]})" if key in notes else ""
        if allowed[0] == "list":
            opts = ", ".join(json.dumps(o) for o in allowed[1:])
            rules.append(f"- {key}: a list with zero or more of {opts}{note}")
            template.append(f'  "{key}": []')
        else:
            opts = ", ".join(json.dumps(o) for o in allowed)
            rules.append(f"- {key}: exactly one of {opts}{note}")
            template.append(f'  "{key}": ""')
    return (
        f"Examine this {schema['modality']}.\n"
        "Describe only what is directly visible in THIS image. Use \"absent\" when a "
        "structure is not seen. Do not name a diagnosis. Do not estimate physical size.\n"
        "If no tissue or lesion is visible, set target_visible to \"no\" and use "
        "\"absent\", \"none\" or \"not assessable\" for the other fields.\n\n"
        "Fields and allowed values:\n" + "\n".join(rules) + "\n\n"
        "Fill in this JSON object and output ONLY the filled-in object: double quotes, "
        "no comments, no markdown, no text before or after it.\n"
        "{\n" + ",\n".join(template) + "\n}"
    )


def assert_no_label_leak(prompt, schema):
    low = prompt.lower()
    leaked = [name for name in schema["labels"].values() if name.lower() in low]
    if leaked:
        raise ValueError(f"Prompt contains class-label names {leaked}; remove them.")


# ── Filenames ────────────────────────────────────────────────────────────────

_FNAME_RE = re.compile(r"^([a-zA-Z]+)(\d+)_(\d+)$")


def parse_filename(filename):
    """'train123_5.png' -> ('train', 123, 5) i.e. (split, index, label)."""
    m = _FNAME_RE.match(os.path.splitext(os.path.basename(filename))[0])
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


# ── Image preprocessing ──────────────────────────────────────────────────────

def mask_crop(img, mask):
    import numpy as np
    arr, m = np.array(img), np.array(mask) > 0
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return img
    arr = arr * m[:, :, None]
    return Image.fromarray(arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


def pad_square(img):
    """Black-pad to square; the processor then resizes to the model resolution."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def load_image(path, mask_dir=None):
    img = Image.open(path).convert("RGB")
    if mask_dir:
        mpath = os.path.join(mask_dir, "mask_" + os.path.basename(path))
        if os.path.exists(mpath):
            img = mask_crop(img, Image.open(mpath).convert("L"))
    return pad_square(img)


# ── Output parsing ───────────────────────────────────────────────────────────

def _loads_lenient(s):
    """json.loads, then common LLM slips: comments, trailing commas, single quotes."""
    import ast
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    s = re.sub(r"//[^\n]*", "", s)               # // comments
    s = re.sub(r",\s*([}\]])", r"\1", s)          # trailing commas
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    try:                                          # Python-style dict: 'a': ['b']
        py = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False",
                    re.sub(r"\bnull\b", "None", s)))
        obj = ast.literal_eval(py)
        return obj if isinstance(obj, dict) else None
    except (ValueError, SyntaxError):
        return None


def extract_json(text):
    """Return the first JSON-like object in a model answer, or None.

    Handles code fences, text before/after the object, single quotes, comments,
    trailing commas, and answers cut off before the closing brace."""
    text = re.sub(r"<unused\d+>", "", text)  # MedGemma 1.5 control tokens, e.g. <unused94>
    text = re.sub(r"```(?:json)?", "", text)
    text = re.sub(r"^\s*json\s*(?=\{)", "", text)  # "json" label left over after the token
    for start in [m.start() for m in re.finditer(r"\{", text)]:
        end = text.rfind("}")
        if end > start:
            obj = _loads_lenient(text[start:end + 1])
            if isinstance(obj, dict):
                return obj
        # Truncated: keep complete lines only and close the object.
        body = text[start:].rstrip()
        lines = body.split("\n")
        while len(lines) > 1:
            obj = _loads_lenient("\n".join(lines).rstrip().rstrip(",") + "\n}")
            if isinstance(obj, dict):
                return obj
            lines.pop()
    return None


def _match_option(value, options):
    v = str(value).strip().lower()
    if v in options:
        return v
    # Tolerate minor wording: prefer the longest option contained in the answer
    # ("irregular dots" -> "irregular", not "regular"), else a unique option that
    # contains the answer. Ambiguous answers are rejected.
    inside = sorted((o for o in options if re.search(r"\b" + re.escape(o) + r"\b", v)),
                    key=len, reverse=True)
    if inside and (len(inside) == 1 or len(inside[0]) > len(inside[1])):
        return inside[0]
    around = [o for o in options if v and v in o]
    return around[0] if len(around) == 1 else None


UNKNOWN = "not assessable"
UNKNOWN_VALUES = {"not assessable", "not assessed", "unknown", "cannot be assessed",
                  "cannot assess", "indeterminate", "uncertain", "n/a", "na"}


def normalise(obj, schema):
    """Return (attributes, errors). Attributes follow schema order and vocabulary."""
    errors, out = [], collections.OrderedDict()
    if not isinstance(obj, dict):
        return None, ["no JSON object"]
    lowered = {str(k).strip().lower(): v for k, v in obj.items()}
    synonyms = schema.get("synonyms", {})
    for key, allowed in schema["fields"].items():
        if key not in lowered:
            errors.append(f"missing {key}")
            continue
        val = lowered[key]
        syn = synonyms.get(key, {})
        fix = lambda v: syn.get(str(v).strip().lower(), v)
        if allowed[0] == "list":
            vals = [fix(v) for v in (val if isinstance(val, list) else [val])]
            mapped = [_match_option(v, allowed[1:]) for v in vals]
            bad = [v for v, m in zip(vals, mapped) if m is None and str(v).strip()]
            if bad:
                errors.append(f"{key}: invalid {bad}")
            out[key] = sorted({m for m in mapped if m}, key=allowed[1:].index)
        else:
            m = _match_option(fix(val), allowed)
            if m is None and str(val).strip().lower() in UNKNOWN_VALUES:
                # e.g. "not assessable" on an absent/present field: keep the answer,
                # record the field as unknown (not offered in the prompt on purpose,
                # so it does not become a default).
                m = UNKNOWN
            if m is None:
                errors.append(f"{key}: invalid {val!r}")
            else:
                out[key] = m
    return out, errors


def render_caption(attrs, schema):
    """Fixed-order sentence: same structure for every image."""
    parts = [schema["modality"]]
    for key in schema["fields"]:
        if key == "target_visible" or key not in attrs:
            continue
        val = attrs[key]
        if isinstance(val, list):
            val = ", ".join(val) if val else "none"
        parts.append(f"{key.replace('_', ' ')}: {val}")
    return "; ".join(parts) + "."


# ── Model ────────────────────────────────────────────────────────────────────

def _log(msg):
    try:
        from tqdm import tqdm
        tqdm.write(msg)  # keeps progress bars intact
    except ImportError:
        print(msg)
    sys.stdout.flush()


def report_environment(torch):
    """Print the facts that decide whether generation is fast, slow or impossible."""
    _log(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        _log("WARNING: no CUDA GPU visible to PyTorch -> the model runs on CPU and each "
             "image can take many minutes. Install a CUDA build of PyTorch "
             "(see pytorch.org 'Get started') and check `nvidia-smi`.")
        return
    i = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(i)
    free, total = torch.cuda.mem_get_info(i)
    _log(f"GPU {i}: {props.name}, compute capability {props.major}.{props.minor}, "
         f"{free / 2**30:.1f} / {total / 2**30:.1f} GiB free")
    if not torch.cuda.is_bf16_supported():
        _log("WARNING: this GPU has no native bfloat16 (pre-Ampere, e.g. GTX 10xx/RTX 20xx/"
             "T4). MedGemma runs in bf16, which is emulated here and much slower.")
    if free < 10 * 2**30:
        _log("NOTE: <10 GiB free; the bf16 4B model needs ~9 GiB plus activations. Layers "
             "that do not fit are offloaded to CPU/disk, which is extremely slow. "
             "Use --quantize (needs ~4 GiB) and/or --batch-size 1.")


def report_placement(model):
    dmap = getattr(model, "hf_device_map", None) or {}
    where = collections.Counter(str(v) for v in dmap.values())
    _log(f"Model placement: {dict(where) or str(model.device)}")
    if any(d in ("cpu", "disk") for d in where):
        _log("WARNING: part of the model is offloaded to CPU/disk because it does not fit "
             "in GPU memory -> generation will be extremely slow. Re-run with --quantize, "
             "close other GPU programs, or use a larger GPU.")


class Captioner:
    def __init__(self, model_id, quantize):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self.torch = torch
        self.log_timing = False
        report_environment(torch)
        qcfg = None
        if quantize:
            qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, quantization_config=qcfg,
            device_map="auto").eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"
        self.image_token_id = getattr(self.processor, "image_token_id", None)
        report_placement(self.model)

    def _messages(self, prompt):
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": prompt}]},
        ]

    def generate(self, images, prompts, max_new_tokens, sample=False, temperature=0.4,
                 streamer=None):
        import time
        torch = self.torch
        t0 = time.time()
        texts = [self.processor.apply_chat_template(self._messages(p), tokenize=False,
                                                    add_generation_prompt=True)
                 for p in prompts]
        # Processor (not tokenizer) -> images are encoded into pixel_values and the
        # image placeholder is expanded into image tokens.
        inputs = self.processor(text=texts, images=[[im] for im in images],
                                padding=True, return_tensors="pt").to(self.model.device)
        if "pixel_values" not in inputs:
            raise RuntimeError("pixel_values missing: images were not passed to the model")
        inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
        if self.image_token_id is not None:
            n_img_tok = (inputs["input_ids"] == self.image_token_id).sum(dim=1)
            if (n_img_tok == 0).any():
                raise RuntimeError("no image tokens in some prompts")

        gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=sample)
        if sample:
            gen_kwargs.update(temperature=temperature, top_p=0.9)
        if streamer is not None:
            gen_kwargs["streamer"] = streamer
        input_len = inputs["input_ids"].shape[-1]
        if self.log_timing:
            _log(f"  generate: {len(images)} image(s), {input_len} prompt tokens, "
                 f"up to {max_new_tokens} new tokens{' (sampled retry)' if sample else ''} ...")
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kwargs)
        if self.log_timing:
            dt = time.time() - t0
            n_new = out.shape[-1] - input_len
            _log(f"  generate: done in {dt:.1f}s ({n_new} new tokens, "
                 f"{n_new * len(images) / max(dt, 1e-6):.1f} tok/s over the batch)")
        return self.processor.batch_decode(out[:, input_len:], skip_special_tokens=True)

    def describe(self, images, prompt, schema, max_new_tokens, retries):
        """Greedy pass for the batch, then sampled retries for invalid outputs."""
        raws = self.generate(images, [prompt] * len(images), max_new_tokens)
        results = []
        for img, raw in zip(images, raws):
            attrs, errors = normalise(extract_json(raw), schema)
            tries = 0
            while errors and tries < retries:
                tries += 1
                retry_prompt = prompt + "\nReturn ONLY valid JSON with exactly the keys and allowed values above."
                raw = self.generate([img], [retry_prompt], max_new_tokens, sample=True)[0]
                attrs, errors = normalise(extract_json(raw), schema)
            results.append({"attributes": attrs, "errors": errors, "raw": raw,
                            "retries": tries})
        return results


# ── Modes ────────────────────────────────────────────────────────────────────

def list_images(image_path, split=None, required=True):
    if not os.path.isdir(image_path):
        raise SystemExit(f"--image-path {image_path!r} is not a directory")
    names = sorted(os.listdir(image_path))
    files = []
    for f in names:
        p = parse_filename(f)
        if p and (split is None or p[0] == split):
            files.append((f, *p))
    if required and not files:
        sample = names[:5]
        splits = collections.Counter(p[0] for p in map(parse_filename, names) if p)
        raise SystemExit(
            f"No images matching '<split><index>_<label>.png' with split={split!r} in "
            f"{image_path!r}.\n  {len(names)} entries in folder, e.g. {sample}\n"
            f"  parseable images per split: {dict(splits) or 'none'}")
    print(f"Found {len(files)} images (split={split!r}) in {image_path}", flush=True)
    return files


def run_caption(args, schema, prompt, cap):
    files = list_images(args.image_path, args.split)
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{args.dataset}_{args.split}_captions.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            done = {json.loads(l)["file"] for l in fh if l.strip()}
    todo = [f for f in files if f[0] not in done]
    print(f"{len(files)} images in split '{args.split}', {len(done)} done, {len(todo)} to go")

    from tqdm import tqdm
    n_err = 0
    with open(out_path, "a", encoding="utf-8") as fh:
        for i in tqdm(range(0, len(todo), args.batch_size), unit="batch"):
            batch = todo[i:i + args.batch_size]
            images = [load_image(os.path.join(args.image_path, f[0]), args.mask_path)
                      for f in batch]
            res = cap.describe(images, prompt, schema, args.max_new_tokens, args.retries)
            for (fname, split, idx, label), r in zip(batch, res):
                ok = not r["errors"]
                n_err += not ok
                rec = {
                    "file": fname, "split": split, "index": idx,
                    "label": label,  # metadata only; never used in the prompt
                    "label_name": schema["labels"].get(label),
                    "valid": ok,
                    "attributes": r["attributes"],
                    "caption": render_caption(r["attributes"] or {}, schema),
                    "errors": r["errors"], "retries": r["retries"], "raw": r["raw"],
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
    print(f"Done -> {out_path} ({n_err} invalid after retries)")


def field_agreement(a, b, schema, keys=None):
    keys = keys or [k for k in schema["fields"] if k != "target_visible"]
    if not a or not b:
        return None
    return sum(a.get(k) == b.get(k) for k in keys) / len(keys)


def _signature(attrs):
    """Answer content without target_visible (which models tend to answer 'yes')."""
    return json.dumps({k: v for k, v in (attrs or {}).items() if k != "target_visible"},
                      sort_keys=True)


def summarize_sanity(rows, schema, constant_share=0.9):
    """Decide whether answers depend on the image.

    v1 required target_visible == "no" for black images and averaged agreement over
    all fields. In the first real run MedGemma always answered target_visible "yes"
    yet gave black images a distinct answer, and near-constant fields ("absent" for
    almost every image) inflated agreement. v2 therefore checks that the black-image
    answer differs from real-image answers, and measures agreement only on fields
    that actually vary across real images.
    """
    def mean(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else float("nan")

    reals = [r["real"] for r in rows if r["real"]] + \
            [r["other_attrs"] for r in rows if r["other_attrs"]]
    fields = [k for k in schema["fields"] if k != "target_visible"]
    field_top_share = {}
    for k in fields:
        c = collections.Counter(json.dumps(x.get(k), sort_keys=True) for x in reals)
        field_top_share[k] = (round(c.most_common(1)[0][1] / len(reals), 2) if reals else None)
    informative = [k for k, s in field_top_share.items() if s is not None and s < constant_share]
    keys = informative if len(informative) >= 2 else fields

    real_sigs = {_signature(x) for x in reals}
    black_in_real = [(_signature(r["black"]) in real_sigs) if r["black"] else None for r in rows]
    for r in rows:  # informative-field agreement per row, kept in the report
        r["agree_real_other_informative"] = field_agreement(r["real"], r["other_attrs"], schema, keys)
        r["agree_real_black_informative"] = field_agreement(r["real"], r["black"], schema, keys)

    errors = collections.Counter(e.split(":")[0] for r in rows
                                 for errs in r.get("errors", {}).values() for e in errs)
    s = {
        "n": len(rows),
        "valid_rate": mean([r["valid"] for r in rows]),
        "black_differs_from_real_rate": mean([r["black_differs_from_real"] for r in rows]),
        "black_matches_any_real_answer_rate": mean(black_in_real),
        "black_not_visible_rate": mean([r["black_says_not_visible"] for r in rows]),
        "identical_caption_real_other_rate": mean([r["same_caption_real_other"] for r in rows]),
        "informative_fields": informative,
        "near_constant_fields": [k for k in fields if k not in informative],
        "field_top_value_share": field_top_share,
        "mean_agree_real_other_informative": mean([r["agree_real_other_informative"] for r in rows]),
        "mean_agree_real_black_informative": mean([r["agree_real_black_informative"] for r in rows]),
        "mean_agree_real_other_all_fields": mean([r["agree_real_other"] for r in rows]),
        "error_counts_by_field": dict(errors),
        "unknown_counts_by_field": {  # "not assessable" on fields that do not offer it
            k: n for k in fields
            if UNKNOWN not in schema["fields"][k]
            and (n := sum(x.get(k) == UNKNOWN for x in reals))},
    }
    checks = {
        "black answer differs from the real answer (>=90% of images)":
            s["black_differs_from_real_rate"] >= 0.9,
        "black answer never given to a real image (<=10%)":
            s["black_matches_any_real_answer_rate"] <= 0.1,
        "real vs other-class captions rarely identical (<30%)":
            s["identical_caption_real_other_rate"] < 0.3,
        "real vs other-class agreement on informative fields < 0.75":
            s["mean_agree_real_other_informative"] < 0.75,
    }
    s["checks"] = {k: bool(v) for k, v in checks.items()}
    if s["valid_rate"] < 0.5:
        s["verdict"] = ("INCONCLUSIVE: most outputs were not valid JSON; see 'raw' in the "
                        "report (try a larger --max-new-tokens)")
    elif all(checks.values()):
        s["verdict"] = "PASS: answers depend on the image"
    else:
        s["verdict"] = "WARN: answers may not depend on the image (see 'checks')"
    if len(informative) < 2:
        s["note"] = "fewer than 2 fields vary across images; agreement uses all fields"
    return s


def run_sanity(args, schema, prompt, cap):
    """Caption each image three ways: real, all-black, and a different-class image.

    If the model truly looks at the image:
      * black images get target_visible = "no",
      * real-vs-other agreement is clearly below 1 and captions differ.
    An image-blind pipeline (like the old one) gives near-identical outputs.
    """
    rng = random.Random(args.seed)
    files = list_images(args.image_path, args.split)
    by_label = collections.defaultdict(list)
    for f in files:
        by_label[f[3]].append(f)
    labels = sorted(by_label)
    if len(labels) < 2:
        raise SystemExit(f"Sanity check needs >=2 classes in split {args.split!r}; found {labels}")
    picks = []
    while len(picks) < args.sanity_check:  # stratified round-robin over labels
        for lab in labels:
            if len(picks) < args.sanity_check:
                picks.append(rng.choice(by_label[lab]))

    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"{args.dataset}_sanity_check.json")
    print(f"Sanity check on {len(picks)} images x 3 variants (real / black / other); "
          f"partial results are saved to {path} after every image.", flush=True)

    from tqdm import tqdm
    rows = []
    for i, f in enumerate(tqdm(picks, unit="img")):
        other = rng.choice([g for g in files if g[3] != f[3]])
        real = load_image(os.path.join(args.image_path, f[0]), args.mask_path)
        oth = load_image(os.path.join(args.image_path, other[0]), args.mask_path)
        black = Image.new("RGB", real.size, (0, 0, 0))
        r_real, r_black, r_other = cap.describe([real, black, oth], prompt, schema,
                                                args.max_new_tokens, args.retries)
        rows.append({
            "file": f[0], "other": other[0],
            "real": r_real["attributes"], "black": r_black["attributes"],
            "other_attrs": r_other["attributes"],
            "black_says_not_visible": (r_black["attributes"] or {}).get("target_visible") == "no",
            "black_differs_from_real": (r_real["attributes"] is not None
                                        and r_black["attributes"] is not None
                                        and _signature(r_real["attributes"])
                                        != _signature(r_black["attributes"])),
            "agree_real_black": field_agreement(r_real["attributes"], r_black["attributes"], schema),
            "agree_real_other": field_agreement(r_real["attributes"], r_other["attributes"], schema),
            "same_caption_real_other": render_caption(r_real["attributes"] or {}, schema)
            == render_caption(r_other["attributes"] or {}, schema),
            "valid": not (r_real["errors"] or r_black["errors"] or r_other["errors"]),
            "errors": {"real": r_real["errors"], "black": r_black["errors"],
                       "other": r_other["errors"]},
            "raw": {"real": r_real["raw"], "black": r_black["raw"], "other": r_other["raw"]},
        })
        r = rows[-1]
        tqdm.write(f"[{i + 1}/{len(picks)}] {f[0]}: valid={r['valid']} "
                   f"black_not_visible={r['black_says_not_visible']} "
                   f"agree(real,black)={r['agree_real_black']} "
                   f"agree(real,other)={r['agree_real_other']}")
        if i == 0 or not r["valid"]:  # show what the model actually returned
            tqdm.write("  raw(real): " + r_real["raw"][:400].replace("\n", " "))
            if r["errors"]["real"]:
                tqdm.write(f"  errors(real): {r['errors']['real']}")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"partial": True, "rows": rows}, fh, indent=2, ensure_ascii=False)

    summary = summarize_sanity(rows, schema)

    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2))
    print(f"Details -> {path}")


def run_smoke(args, schema, prompt, cap):
    """One image, tokens streamed live: shows immediately whether the model is
    generating, how fast, and what it outputs."""
    from transformers import TextStreamer
    f = list_images(args.image_path, args.split)[0]
    img = load_image(os.path.join(args.image_path, f[0]), args.mask_path)
    _log(f"Smoke test on {f[0]} - tokens should start appearing within seconds:\n")
    streamer = TextStreamer(cap.processor.tokenizer, skip_prompt=True,
                            skip_special_tokens=True)
    cap.log_timing = True
    raw = cap.generate([img], [prompt], args.max_new_tokens, streamer=streamer)[0]
    attrs, errors = normalise(extract_json(raw), schema)
    _log(f"\nparsed OK: {not errors}" + (f" | errors: {errors}" if errors else ""))
    if attrs:
        _log("caption: " + render_caption(attrs, schema))
    if errors:
        n_tok = len(cap.processor.tokenizer(raw, add_special_tokens=False)["input_ids"])
        _log(f"\nraw output ({n_tok} tokens, {len(raw)} chars):\n{raw!r}")
        if n_tok >= args.max_new_tokens - 2:
            _log(f"The answer hit --max-new-tokens ({args.max_new_tokens}) and was cut off; "
                 "re-run with e.g. --max-new-tokens 800.")


def run_dry(args, schema, prompt):
    print("=== SYSTEM ===\n" + SYSTEM_PROMPT + "\n\n=== PROMPT (same for every image) ===\n" + prompt)
    files = list_images(args.image_path, None, required=False)
    print("by split:", dict(collections.Counter(f[1] for f in files)))
    print("by label:", {schema["labels"].get(k, k): v for k, v in
                        sorted(collections.Counter(f[3] for f in files).items())})


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="dermamnist", choices=sorted(SCHEMAS))
    p.add_argument("--image-path", required=True)
    p.add_argument("--mask-path", default=None, help="optional dir with mask_<file>.png")
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--model-id", default="google/medgemma-4b-it",
                   help="any MedGemma image-text checkpoint, e.g. google/medgemma-1.5-4b-it")
    p.add_argument("--quantize", action="store_true", help="4-bit NF4 via bitsandbytes")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--retries", type=int, default=2, help="sampled retries for invalid JSON")
    p.add_argument("--output-dir", default="captions_out")
    p.add_argument("--seed", type=int, default=0)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="print prompt and file stats; no model")
    g.add_argument("--sanity-check", type=int, metavar="N", default=0,
                   help="run the real/black/other-image test on N images and exit")
    g.add_argument("--smoke-test", action="store_true",
                   help="caption ONE image with live token streaming and timing, then exit")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    schema = SCHEMAS[args.dataset]
    prompt = build_prompt(schema)
    assert_no_label_leak(prompt, schema)

    if args.dry_run:
        return run_dry(args, schema, prompt)

    list_images(args.image_path, args.split)  # fail fast before the slow model load
    print(f"Loading {args.model_id} ...", flush=True)
    cap = Captioner(args.model_id, args.quantize)
    print(f"Model loaded on {cap.model.device}", flush=True)
    if args.smoke_test:
        return run_smoke(args, schema, prompt, cap)
    if args.sanity_check:
        cap.log_timing = True  # each image = 3 generations (+ retries); show each one
        return run_sanity(args, schema, prompt, cap)
    return run_caption(args, schema, prompt, cap)


if __name__ == "__main__":
    sys.exit(main())
