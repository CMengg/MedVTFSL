"""Label-free, image-grounded structured captioning of medical images with MedGemma.

What it does
  * Asks a vision-language model (MedGemma / Gemma 3 family) to fill in a fixed
    attribute schema for each image, as JSON, validates the answer against the
    schema's closed vocabularies and renders it into one fixed sentence template.
  * Works for any imaging modality: attribute schemas are JSON files in
    tools/caption_schemas/ (dermoscopy, histopathology_he, abdominal_ct, chest_xray,
    generic), or your own file via --schema path/to/schema.json.
  * Works for common dataset layouts (--layout, auto-detected by default):
      medmnist     <root>/<split><index>_<label>.png      e.g. train123_5.png
      imagefolder  <root>/<class>/*.png  or  <root>/<split>/<class>/*.png
                   (e.g. VT-FSL's /dataset/<name>/base|val|novel/<class>/)
      csv          a manifest with path[,label][,split] columns (--csv)
      flat         <root>/*.png without labels
  * Dataset presets (tools/caption_schemas/presets.json) pick schema, modality text,
    layout and class names for MedMNIST datasets and the BSCD-FSL ISIC / ChestX sets.

Guarantees
  * Images are actually encoded (processor with images; checked every batch).
  * The prompt is the same for every image and never contains a class name. A guard
    refuses to run if any known class name (from the preset, --label-names, or the
    discovered folder/CSV labels) appears in the prompt.
  * Greedy decoding (reproducible); sampling only to retry invalid JSON.
  * No hard-coded token: use `hf auth login` or the HF_TOKEN environment variable.

Usage
  python tools/caption_medgemma.py --list
  python tools/caption_medgemma.py --dataset dermamnist --image-path D:/Dataset/medmnist/dermamnist_224 --dry-run
  python tools/caption_medgemma.py --dataset dermamnist --image-path ... --sanity-check 30
  python tools/caption_medgemma.py --dataset chestx --image-path /dataset/ChestX --split novel
  python tools/caption_medgemma.py --schema generic --modality "retinal fundus photograph" --image-path ./fundus
"""
import argparse
import collections
import csv
import json
import os
import random
import re
import sys

from PIL import Image

SCHEMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "caption_schemas")
PRESETS_FILE = os.path.join(SCHEMA_DIR, "presets.json")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

SYSTEM_PROMPT = (
    "You are a careful medical image annotator. You report only what is visible in "
    "the image, using exactly the allowed values. You never guess a diagnosis."
)

# ── Schemas ──────────────────────────────────────────────────────────────────
# Internal form: fields = OrderedDict(name -> options), where a list field's
# options start with the marker "list". Every schema should have a
# `target_visible` field so a blank image has a correct answer ("no").


def available_schemas():
    return sorted(os.path.splitext(f)[0] for f in os.listdir(SCHEMA_DIR)
                  if f.endswith(".json") and f != "presets.json")


def load_schema(name_or_path):
    path = name_or_path
    if not os.path.isfile(path):
        path = os.path.join(SCHEMA_DIR, name_or_path + ".json")
    if not os.path.isfile(path):
        raise SystemExit(f"Unknown schema {name_or_path!r}. Built-in: {available_schemas()} "
                         "(or pass a path to your own schema .json)")
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return compile_schema(raw, source=path)


def compile_schema(raw, source="<schema>"):
    """Validate a schema dict (file format) and convert it to the internal form."""
    def bad(msg):
        raise SystemExit(f"Invalid schema {source}: {msg}")

    for key in ("name", "modality", "fields"):
        if key not in raw:
            bad(f"missing '{key}'")
    fields, notes = collections.OrderedDict(), {}
    for f in raw["fields"]:
        name, opts = f.get("name"), f.get("options")
        if not name or not isinstance(opts, list) or not opts:
            bad(f"each field needs a 'name' and a non-empty 'options' list: {f}")
        if name in fields:
            bad(f"duplicate field {name!r}")
        opts = [str(o).strip().lower() for o in opts]
        if "list" in opts:
            bad(f"field {name!r}: 'list' is reserved; use \"type\": \"list\"")
        if len(set(opts)) != len(opts):
            bad(f"field {name!r} has duplicate options")
        ftype = f.get("type", "single")
        if ftype not in ("single", "list"):
            bad(f"field {name!r}: type must be 'single' or 'list'")
        fields[name] = (["list"] + opts) if ftype == "list" else opts
        if f.get("note"):
            notes[name] = f["note"]
    synonyms = {}
    for fname, mapping in raw.get("synonyms", {}).items():
        if fname not in fields:
            bad(f"synonyms for unknown field {fname!r}")
        valid = [o for o in fields[fname] if o != "list"]
        for src, dst in mapping.items():
            if dst not in valid:
                bad(f"synonym {src!r} -> {dst!r}: {dst!r} is not an option of {fname!r}")
        synonyms[fname] = {k.lower(): v for k, v in mapping.items()}
    return {
        "name": raw["name"], "version": raw.get("version", 1),
        "modality": raw["modality"], "target": raw.get("target", "structure of interest"),
        "description": raw.get("description", ""),
        "fields": fields, "field_notes": notes, "synonyms": synonyms,
        "source": source,
    }


def load_presets():
    with open(PRESETS_FILE, encoding="utf-8") as fh:
        return {k: v for k, v in json.load(fh).items() if not k.startswith("_")}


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
    empty_rule = ""
    if "target_visible" in schema["fields"]:
        empty_rule = (f"If no {schema['target']} is visible, set target_visible to \"no\" and "
                      "use \"absent\", \"none\" or \"not assessable\" for the other fields.\n")
    return (
        f"Examine this {schema['modality']}.\n"
        "Describe only what is directly visible in THIS image. Use \"absent\" when a "
        "structure is not seen. Do not name a diagnosis. Do not estimate physical size.\n"
        + empty_rule + "\n"
        "Fields and allowed values:\n" + "\n".join(rules) + "\n\n"
        "Fill in this JSON object and output ONLY the filled-in object: double quotes, "
        "no comments, no markdown, no text before or after it.\n"
        "{\n" + ",\n".join(template) + "\n}"
    )


# ── Label-leak guard ─────────────────────────────────────────────────────────

_ID_LIKE = re.compile(r"^(\d+|n\d{8}|[a-z]?\d+)$", re.I)  # numeric ids, WordNet ids


def leak_terms(label_names, records):
    """Class names that must not appear in the prompt."""
    terms = set(label_names.values())
    for r in records:
        terms.update(t for t in (r.label, r.label_id) if t)
    out = set()
    for t in terms:
        t = str(t).strip()
        if len(t) < 3 or _ID_LIKE.match(t):
            continue
        out.add(t.lower())
        out.add(re.sub(r"[_]+", " ", t).lower())
    return sorted(out)


def find_label_leaks(text, terms):
    low = text.lower()
    return [t for t in terms if re.search(r"(?<![a-z])" + re.escape(t) + r"(?![a-z])", low)]


def assert_no_label_leak(prompt, schema_or_terms):
    """Back-compatible helper: accepts a schema with 'labels' or a list of terms."""
    terms = schema_or_terms
    if isinstance(schema_or_terms, dict):
        terms = [str(v).lower() for v in schema_or_terms.get("labels", {}).values()]
    leaked = find_label_leaks(prompt, terms)
    if leaked:
        raise ValueError(f"Prompt contains class-label names {leaked}; remove them.")


# ── Data discovery ───────────────────────────────────────────────────────────

Record = collections.namedtuple("Record", "rel path split label_id label")
_MEDMNIST_RE = re.compile(r"^([a-zA-Z]+)(\d+)_(\d+)$")


def parse_filename(filename):
    """MedMNIST export name: 'train123_5.png' -> ('train', 123, 5) = (split, index, label)."""
    m = _MEDMNIST_RE.match(os.path.splitext(os.path.basename(filename))[0])
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def _is_image(name):
    return os.path.splitext(name)[1].lower() in IMAGE_EXTS


def _images_under(d):
    out = []
    for dirpath, dirnames, filenames in os.walk(d):
        dirnames.sort()
        out.extend(os.path.join(dirpath, f) for f in sorted(filenames) if _is_image(f))
    return out


def _has_direct_images(d):
    return any(_is_image(f) for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)))


def detect_layout(root, csv_path=None):
    if csv_path:
        return "csv"
    entries = sorted(os.listdir(root))
    imgs = [e for e in entries if os.path.isfile(os.path.join(root, e)) and _is_image(e)]
    dirs = [e for e in entries if os.path.isdir(os.path.join(root, e))]
    if imgs and sum(bool(parse_filename(f)) for f in imgs) >= 0.5 * len(imgs):
        return "medmnist"
    if dirs and any(_images_under(os.path.join(root, d)) for d in dirs[:50]):
        return "imagefolder"
    if imgs:
        return "flat"
    raise SystemExit(f"No images found in {root!r} (looked for {sorted(IMAGE_EXTS)}).")


def discover_records(root, layout="auto", csv_path=None, csv_columns="path,label,split",
                     label_names=None):
    """Return (records, layout). Labels are metadata only; never used in prompts."""
    label_names = label_names or {}
    name_of = lambda lid: label_names.get(str(lid), str(lid)) if lid is not None else None
    if root and not os.path.isdir(root) and layout != "csv":
        raise SystemExit(f"--image-path {root!r} is not a directory")
    if layout == "auto":
        layout = detect_layout(root, csv_path)
    recs = []
    if layout == "medmnist":
        for f in sorted(os.listdir(root)):
            p = parse_filename(f)
            if p and _is_image(f):
                recs.append(Record(f, os.path.join(root, f), p[0], str(p[2]), name_of(p[2])))
    elif layout == "imagefolder":
        for d in sorted(os.listdir(root)):
            full = os.path.join(root, d)
            if not os.path.isdir(full):
                continue
            if _has_direct_images(full):                 # <root>/<class>/img
                groups = [("all", d, full)]
            else:                                         # <root>/<split>/<class>/img
                groups = [(d, c, os.path.join(full, c)) for c in sorted(os.listdir(full))
                          if os.path.isdir(os.path.join(full, c))]
            for split, cls, cdir in groups:
                for p in _images_under(cdir):
                    rel = os.path.relpath(p, root).replace(os.sep, "/")
                    recs.append(Record(rel, p, split, cls, label_names.get(cls, cls.replace("_", " "))))
    elif layout == "csv":
        if not csv_path:
            raise SystemExit("--layout csv needs --csv path/to/manifest.csv")
        cols = [c.strip() for c in csv_columns.split(",")]
        pcol, lcol, scol = (cols + [None, None, None])[:3]
        base = root or os.path.dirname(os.path.abspath(csv_path))
        with open(csv_path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if pcol not in (reader.fieldnames or []):
                raise SystemExit(f"CSV {csv_path!r} has no column {pcol!r}; columns: {reader.fieldnames}")
            for row in reader:
                rel = row[pcol].strip()
                path = rel if os.path.isabs(rel) else os.path.join(base, rel)
                lid = row.get(lcol, "").strip() if lcol else ""
                split = row.get(scol, "").strip() if scol else ""
                recs.append(Record(rel.replace(os.sep, "/"), path, split or "all",
                                   lid or None, name_of(lid) if lid else None))
    elif layout == "flat":
        for f in sorted(os.listdir(root)):
            if _is_image(f) and os.path.isfile(os.path.join(root, f)):
                recs.append(Record(f, os.path.join(root, f), "all", None, None))
    else:
        raise SystemExit(f"Unknown layout {layout!r}")
    return recs, layout


def select_split(records, split, root, layout):
    if split is None:
        sel = records
    else:
        sel = [r for r in records if r.split == split]
    if not sel:
        splits = dict(collections.Counter(r.split for r in records))
        hint = ""
        if layout == "medmnist" and not records:
            hint = "\n  (medmnist layout expects files named <split><index>_<label>.png)"
        raise SystemExit(f"No images for split={split!r} in {root!r} (layout {layout}). "
                         f"Splits found: {splits or 'none'}{hint}")
    print(f"Found {len(sel)} images (split={split!r}, layout={layout}) in {root}", flush=True)
    return sel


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

def _schema_tag(schema):
    return f"{schema['name']}@v{schema['version']}"


def run_caption(args, schema, prompt, cap, records):
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir,
                            f"{args.run_name}_{args.split or 'all'}_captions.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            done = {json.loads(l)["file"] for l in fh if l.strip()}
    todo = [r for r in records if r.rel not in done]
    print(f"{len(records)} images, {len(done)} already done, {len(todo)} to go -> {out_path}")

    from tqdm import tqdm
    n_err = 0
    with open(out_path, "a", encoding="utf-8") as fh:
        for i in tqdm(range(0, len(todo), args.batch_size), unit="batch"):
            batch = todo[i:i + args.batch_size]
            images = [load_image(r.path, args.mask_path) for r in batch]
            res = cap.describe(images, prompt, schema, args.max_new_tokens, args.retries)
            for rec_in, r in zip(batch, res):
                ok = not r["errors"]
                n_err += not ok
                rec = {
                    "file": rec_in.rel, "split": rec_in.split,
                    "label_id": rec_in.label_id,  # metadata only; never used in the prompt
                    "label": rec_in.label,
                    "schema": _schema_tag(schema), "model": args.model_id,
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


def per_label_field_counts(rows, schema):
    """label -> field -> value counts, over real and other-class answers."""
    out = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for r in rows:
        for lab, attrs in ((r.get("label"), r.get("real")), (r.get("other_label"), r.get("other_attrs"))):
            if lab is None or not attrs:
                continue
            for k in schema["fields"]:
                if k == "target_visible":
                    continue
                v = attrs.get(k)
                for item in (v if isinstance(v, list) else [v]):
                    out[lab][k][str(item)] += 1
    return {lab: {k: dict(c.most_common()) for k, c in fs.items()} for lab, fs in sorted(out.items())}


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
        "schema": _schema_tag(schema),
        "modality": schema["modality"],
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
        "real vs other captions rarely identical (<30%)":
            s["identical_caption_real_other_rate"] < 0.3,
        "real vs other agreement on informative fields < 0.75":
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
    if any(r.get("label") is not None for r in rows):
        s["per_label_field_counts"] = per_label_field_counts(rows, schema)
    else:
        s["note_labels"] = "no labels found: 'other' images were picked at random"
    return s


def pick_sanity_images(records, n, rng):
    """Stratified over labels when labels exist; 'other' is from a different label
    (or just a different image when there are no labels)."""
    by_label = collections.defaultdict(list)
    for r in records:
        by_label[r.label_id].append(r)
    labels = sorted(by_label, key=str)
    labelled = len([l for l in labels if l is not None]) >= 2
    if len(records) < 2:
        raise SystemExit("Sanity check needs at least 2 images.")
    picks = []
    if labelled:
        while len(picks) < n:  # stratified round-robin over labels
            for lab in labels:
                if len(picks) < n:
                    picks.append(rng.choice(by_label[lab]))
    else:
        picks = [rng.choice(records) for _ in range(n)]
    pairs = []
    for r in picks:
        pool = [g for g in records if g.label_id != r.label_id] if labelled else \
               [g for g in records if g.rel != r.rel]
        pairs.append((r, rng.choice(pool)))
    return pairs


def run_sanity(args, schema, prompt, cap, records):
    """Caption each image three ways: real, all-black, and a different(-class) image.

    If the model truly looks at the image, the black image gets an answer of its own
    and real vs other answers differ. An image-blind pipeline gives the same answer.
    """
    rng = random.Random(args.seed)
    pairs = pick_sanity_images(records, args.sanity_check, rng)

    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"{args.run_name}_sanity_check.json")
    print(f"Sanity check on {len(pairs)} images x 3 variants (real / black / other); "
          f"partial results are saved to {path} after every image.", flush=True)

    from tqdm import tqdm
    rows = []
    for i, (f, other) in enumerate(tqdm(pairs, unit="img")):
        real = load_image(f.path, args.mask_path)
        oth = load_image(other.path, args.mask_path)
        black = Image.new("RGB", real.size, (0, 0, 0))
        r_real, r_black, r_other = cap.describe([real, black, oth], prompt, schema,
                                                args.max_new_tokens, args.retries)
        rows.append({
            "file": f.rel, "label": f.label, "other": other.rel, "other_label": other.label,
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
        tqdm.write(f"[{i + 1}/{len(pairs)}] {f.rel}: valid={r['valid']} "
                   f"black_differs={r['black_differs_from_real']} "
                   f"agree(real,black)={r['agree_real_black']} "
                   f"agree(real,other)={r['agree_real_other']}")
        if i == 0 or not r["valid"]:  # show what the model actually returned
            tqdm.write("  raw(real): " + r_real["raw"][:400].replace("\n", " "))
            if r["errors"]["real"]:
                tqdm.write(f"  errors(real): {r['errors']['real']}")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"partial": True, "rows": rows}, fh, indent=2, ensure_ascii=False)

    summary = summarize_sanity(rows, schema)
    summary["model"] = args.model_id

    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_label_field_counts"},
                     indent=2))
    print(f"Details (incl. per-label field counts) -> {path}")


def run_smoke(args, schema, prompt, cap, records):
    """One image, tokens streamed live: shows immediately whether the model is
    generating, how fast, and what it outputs."""
    from transformers import TextStreamer
    f = records[0]
    img = load_image(f.path, args.mask_path)
    _log(f"Smoke test on {f.rel} - tokens should start appearing within seconds:\n")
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


def run_dry(args, schema, prompt, records, layout, terms):
    print(f"=== SCHEMA === {_schema_tag(schema)} ({schema['source']})")
    print(f"=== MODALITY === {schema['modality']}")
    print("=== SYSTEM ===\n" + SYSTEM_PROMPT + "\n\n=== PROMPT (same for every image) ===\n" + prompt)
    print(f"\n=== DATA === layout={layout}, {len(records)} images")
    print("by split:", dict(collections.Counter(r.split for r in records)))
    labels = collections.Counter(r.label for r in records)
    shown = dict(labels.most_common(25))
    print("by label:", shown, "(+ more)" if len(labels) > 25 else "")
    print(f"label-leak guard: checked {len(terms)} class-name terms -> OK")


def run_list():
    print("Schemas (tools/caption_schemas/*.json, or pass your own file):")
    for name in available_schemas():
        s = load_schema(name)
        print(f"  {name:20s} v{s['version']}  {len(s['fields'])} fields  - {s['description'][:90]}")
    print("\nDataset presets (--dataset):")
    for name, p in load_presets().items():
        print(f"  {name:16s} schema={p['schema']:18s} layout={p.get('layout', 'auto'):11s} "
              f"{p.get('modality', '')}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_argument_group("what to describe")
    what.add_argument("--dataset", default=None,
                      help="preset name (see --list), e.g. dermamnist, pathmnist, chestx, isic")
    what.add_argument("--schema", default=None,
                      help="built-in schema name or path to a schema .json (overrides the preset)")
    what.add_argument("--modality", default=None,
                      help="modality text used in the prompt, e.g. 'retinal fundus photograph'")
    what.add_argument("--label-names", default=None,
                      help="JSON file mapping label id -> class name (reports + leak guard only)")
    what.add_argument("--allow-label-terms", action="store_true",
                      help="run even if a class name appears in the prompt (not recommended)")
    data = p.add_argument_group("data")
    data.add_argument("--image-path", default=None, help="dataset root folder")
    data.add_argument("--layout", default=None,
                      choices=["auto", "medmnist", "imagefolder", "csv", "flat"])
    data.add_argument("--csv", default=None, help="manifest for --layout csv")
    data.add_argument("--csv-columns", default="path,label,split",
                      help="CSV column names for path[,label][,split]")
    data.add_argument("--split", default=None,
                      help="only this split (e.g. train, val, test, base, novel); default all")
    data.add_argument("--mask-path", default=None, help="optional dir with mask_<file>.png")
    model = p.add_argument_group("model and output")
    model.add_argument("--model-id", default="google/medgemma-1.5-4b-it",
                       help="MedGemma / Gemma 3 image-text checkpoint")
    model.add_argument("--quantize", action="store_true", help="4-bit NF4 via bitsandbytes")
    model.add_argument("--batch-size", type=int, default=8)
    model.add_argument("--max-new-tokens", type=int, default=400)
    model.add_argument("--retries", type=int, default=2, help="sampled retries for invalid JSON")
    model.add_argument("--output-dir", default="captions_out")
    model.add_argument("--run-name", default=None,
                       help="prefix of output files (default: preset or schema name)")
    model.add_argument("--seed", type=int, default=0)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="list schemas and presets, then exit")
    g.add_argument("--dry-run", action="store_true", help="print prompt and file stats; no model")
    g.add_argument("--sanity-check", type=int, metavar="N", default=0,
                   help="run the real/black/other-image test on N images and exit")
    g.add_argument("--smoke-test", action="store_true",
                   help="caption ONE image with live token streaming and timing, then exit")
    return p.parse_args(argv)


def resolve_config(args):
    """Merge preset defaults with explicit arguments. Returns (schema, label_names)."""
    preset = {}
    if args.dataset:
        presets = load_presets()
        if args.dataset not in presets:
            raise SystemExit(f"Unknown --dataset {args.dataset!r}. Presets: {sorted(presets)} "
                             "(or use --schema/--modality for any other dataset)")
        preset = presets[args.dataset]
    schema_name = args.schema or preset.get("schema")
    if not schema_name:
        raise SystemExit("Choose a dataset preset (--dataset) or a schema (--schema). "
                         "Run with --list to see both.")
    schema = load_schema(schema_name)
    modality = args.modality or preset.get("modality")
    if modality:
        schema["modality"] = modality
    label_names = dict(preset.get("label_names", {}))
    if args.label_names:
        with open(args.label_names, encoding="utf-8") as fh:
            label_names.update({str(k): str(v) for k, v in json.load(fh).items()})
    args.layout = args.layout or preset.get("layout", "auto")
    args.run_name = args.run_name or args.dataset or schema["name"]
    return schema, label_names


def main(argv=None):
    args = parse_args(argv)
    if args.list:
        return run_list()
    schema, label_names = resolve_config(args)
    prompt = build_prompt(schema)
    if not args.image_path and not args.csv:
        raise SystemExit("--image-path is required (or --csv for --layout csv)")

    all_records, layout = discover_records(args.image_path, args.layout, args.csv,
                                           args.csv_columns, label_names)
    records = select_split(all_records, args.split, args.image_path or args.csv, layout)

    terms = leak_terms(label_names, all_records)
    leaked = find_label_leaks(SYSTEM_PROMPT + "\n" + prompt, terms)
    if leaked:
        msg = (f"Class names appear in the prompt: {leaked}. The model would be told the "
               "label vocabulary. Reword the schema/modality, or pass --allow-label-terms "
               "if these words are generic visual terms here.")
        if not args.allow_label_terms:
            raise SystemExit(msg)
        print("WARNING: " + msg, flush=True)

    if args.dry_run:
        return run_dry(args, schema, prompt, records, layout, terms)

    print(f"Schema {_schema_tag(schema)}; loading {args.model_id} ...", flush=True)
    cap = Captioner(args.model_id, args.quantize)
    print(f"Model loaded on {cap.model.device}", flush=True)
    if args.smoke_test:
        return run_smoke(args, schema, prompt, cap, records)
    if args.sanity_check:
        cap.log_timing = True  # each image = 3 generations (+ retries); show each one
        return run_sanity(args, schema, prompt, cap, records)
    return run_caption(args, schema, prompt, cap, records)


if __name__ == "__main__":
    sys.exit(main())
