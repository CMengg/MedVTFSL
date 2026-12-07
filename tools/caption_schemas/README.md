# Caption schemas and dataset presets

`tools/caption_medgemma.py` asks the model to fill in an **attribute schema** for each
image. A schema is a JSON file describing one imaging modality. Datasets are mapped to a
schema by a **preset** in `presets.json`, or chosen directly on the command line.

```bash
python tools/caption_medgemma.py --list                       # schemas and presets
python tools/caption_medgemma.py --dataset dermamnist --image-path <root> --dry-run
python tools/caption_medgemma.py --schema generic --modality "retinal fundus photograph" --image-path <root> --dry-run
python tools/caption_medgemma.py --schema my_schema.json --image-path <root> --dry-run
```

## Built-in schemas

| Schema | For | Status |
|---|---|---|
| `dermoscopy` | ISIC, HAM10000, DermaMNIST | v3, refined over three 30-image sanity runs with MedGemma 1.5 4B |
| `histopathology_he` | H&E patches (PathMNIST, NCT-CRC-HE) | v1, not yet sanity-checked |
| `abdominal_ct` | CT organ crops (OrganA/C/SMNIST) | v1, not yet sanity-checked |
| `chest_xray` | ChestX-ray14 / BSCD-FSL ChestX, PneumoniaMNIST | v1, not yet sanity-checked |
| `generic` | any modality without its own schema | v1, coarse; set `--modality` |

## Schema format

```json
{
  "name": "fundus",
  "version": 1,
  "modality": "color fundus photograph of the retina",
  "target": "retina",
  "description": "one line shown by --list",
  "fields": [
    {"name": "target_visible", "options": ["yes", "no"]},
    {"name": "optic_disc_cup", "options": ["small", "medium", "large", "not assessable"],
     "note": "cup size relative to the disc"},
    {"name": "lesions", "type": "list",
     "options": ["dot hemorrhages", "hard exudates", "cotton-wool spots"],
     "note": "[] if none"}
  ],
  "synonyms": {"lesions": {"exudates": "hard exudates"}}
}
```

- `fields` are asked in this order. `type: "list"` allows zero or more options; otherwise exactly one.
- Keep `target_visible`: the sanity check's black image needs an answer that means "nothing here".
- `note` is shown to the model next to the field (short definitions help).
- `synonyms` map words the model uses to your options (each target must be an option).
- Answers outside the options are rejected; `"not assessable"` on a field that does not
  offer it is recorded as unknown instead of failing the answer.

## Rules that keep captions usable for few-shot research

1. **No class names in the prompt.** The script refuses to run if any class name from the
   preset, `--label-names` or the discovered folder/CSV labels appears in the prompt. Describe
   what is visible ("round dark area"), not findings that are your classes ("nodule").
2. **Closed vocabularies, few options.** Free text drifts; 3–8 options per field compare well.
3. **Run the sanity check before captioning everything**
   (`--sanity-check 30`), and look at `field_top_value_share`: a field where one value
   covers ≥ 90% of images carries no information. Drop or reword it and bump `version`.
4. Record changes in `history` (see `dermoscopy.json`) so results can be traced to a schema version.

## Data layouts (`--layout`, auto-detected)

| Layout | Structure | Labels from |
|---|---|---|
| `medmnist` | `<root>/<split><index>_<label>.png` | filename (+ preset class names) |
| `imagefolder` | `<root>/<class>/*` or `<root>/<split>/<class>/*` (VT-FSL `base/val/novel`) | folder names |
| `csv` | `--csv manifest.csv --csv-columns path,label,split` | CSV |
| `flat` | `<root>/*` | none (sanity check pairs random images) |
