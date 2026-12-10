# MedVTFSL pipeline: DermaMNIST few-shot with caption-guided image-to-image third views

Protocol: class-disjoint split of DermaMNIST — **3 base classes** (3-way meta-training),
**2 val classes** (2-way validation, selects `k` and the best epoch), **2 novel classes**
(2-way test). Replace the class ids below with your split.

Everything runs from the repository root. Paths use `D:/Dataset`; change them to yours.

## 0. Smoke test first (minutes)

Steps 2–4 below have only been checked offline (no GPU here). Before long runs:

```bash
python method/train.py --dataset DermaMNIST --data-root D:/Dataset/fsl --semantic semantic/DermaMNIST_semantic_clip_cot.pth --init checkpoint/DermaMNIST/visformer-t/best-1shot.pth --train-way 3 --way 2 --shot 1 --epoch 1 --episode 20 --num_workers 0 --third-view none --name smoke_ --overwrite
```

## 1. Split and class texts

```bash
python tools/prepare_fsl_split.py --src D:/Dataset/medmnist/dermamnist_224 --out D:/Dataset/fsl --name DermaMNIST --preset dermamnist --base 5,4,2 --val 1,0 --novel 3,6
```
```bash
python tools/build_semantic.py --texts tools/class_texts/dermamnist.json --out semantic/DermaMNIST_semantic_clip_cot.pth --check-root D:/Dataset/fsl/DermaMNIST
```
`tools/class_texts/dermamnist.json` holds class-level descriptions (review them). The output
matches VT-FSL's format: one unnormalized 512-d CLIP text vector per class folder.

## 2. Baseline (fixed VT-FSL)

Pre-train the backbone on the base classes, then meta-tune and test:

```bash
python method/pretrain.py --dataset DermaMNIST --data-root D:/Dataset/fsl --eval-way 2 --eval-shots 1,5 --batch_size 128 --epoch 300 --num_workers 4
```
```bash
python method/train.py --dataset DermaMNIST --data-root D:/Dataset/fsl --semantic semantic/DermaMNIST_semantic_clip_cot.pth --init checkpoint/DermaMNIST/visformer-t/best-1shot.pth --train-way 3 --way 2 --shot 1 --third-view none --name none_
```
```bash
python method/test.py --dataset DermaMNIST --data-root D:/Dataset/fsl --semantic semantic/DermaMNIST_semantic_clip_cot.pth --ckpt save/DermaMNIST/none_1-shot/best.pth --way 2 --shot 1 --third-view none
```

`--third-view none` is the 2-vector row (text + text-fused support only). VT-FSL's original
synthetic images (`--third-view synthetic`) need class-level caches
`data/{training,valid,testing}/{train,val,test}_DermaMNIST_<shot>shot.pt`, which do not exist
for DermaMNIST; a per-class text-to-image folder (`--third-view dir`, see below) replaces them.

What was fixed in the VT-FSL scripts: validation used the training synthetic cache (so `k`
was selected on wrong data — upstream issue #6), `--resume` crashed, `/dataset` was
hard-coded, train/eval ways could not differ, 15 queries were hard-coded, `visformer-t`
was rejected, and `pretrain.py` evaluated 5-way only. `k` is selected on validation and
stored in the checkpoint; `test.py` never tunes it.

## 3. Feasibility probe (step 1 of the plan)

Caption the val/novel images (the captions are for support images; label-free schema):
```bash
python tools/caption_medgemma.py --schema dermoscopy --image-path D:/Dataset/fsl/DermaMNIST --run-name DermaMNIST --output-dir out
```
Then run the probe on ~15 images per class:
```bash
python tools/img2img_probe.py --data-root D:/Dataset/fsl --dataset DermaMNIST --split novel --captions out/DermaMNIST_all_captions.jsonl --class-texts tools/class_texts/dermamnist.json --out probe_out
```
Output: `probe_out/probe_report.json`, a printed table, and `probe_out/grids/<config>.png`.
Configs: `vae_recon` (plain reconstruction) and `<caption|empty|classname>_s<strength>`.

How to read it:
| Metric | Want |
|---|---|
| `fidelity` | below ~0.97 (not a duplicate of the source) |
| `diversity` | clearly above `vae_recon` (which is 0) |
| `class_acc` | close to `real_class_acc` (variants keep their class) |
| `volume_margin` / `collapsed_share` | margin clearly > 0, collapsed near 0 — but a large margin with low `class_acc` means the variant drifted, not that it is good |

Go / no-go: some strength (expected 0.3–0.5) keeps `class_acc` near the real images while
adding diversity, and `caption_*` beats `empty_*`. Look at the grids before trusting numbers.

## 4. Integration (step 3)

Generate the chosen config for every image of each split it is needed for
(base for training, val for model selection, novel for testing):
```bash
python tools/img2img_probe.py --data-root D:/Dataset/fsl --dataset DermaMNIST --split base --all --modes caption --strengths 0.4 --seeds 2 --captions out/DermaMNIST_all_captions.jsonl --out tv
```
(repeat with `--split val` and `--split novel`), then train and test with that folder:
```bash
python method/train.py --dataset DermaMNIST --data-root D:/Dataset/fsl --semantic semantic/DermaMNIST_semantic_clip_cot.pth --init checkpoint/DermaMNIST/visformer-t/best-1shot.pth --train-way 3 --way 2 --shot 1 --third-view dir --third-view-dir tv/variants/caption_s0.40 --name img2img_caption_s04_
```
```bash
python method/test.py --dataset DermaMNIST --data-root D:/Dataset/fsl --semantic semantic/DermaMNIST_semantic_clip_cot.pth --ckpt save/DermaMNIST/img2img_caption_s04_1-shot/best.pth --way 2 --shot 1 --third-view dir --third-view-dir tv/variants/caption_s0.40
```

Per-image folders (`<stem>_v<k>.png`) give each support image its own variant (random variant
during training, `v0` at evaluation). Any other folder of images per class (e.g. text-to-image
samples) is used as a per-class pool. Queries never get third views.

## 5. Ablation table to fill

| Third vertex | `--third-view` | Folder |
|---|---|---|
| none (2-vector baseline) | `none` | — |
| plain VAE reconstruction | `dir` | `.../variants/vae_recon` |
| img2img, no prompt | `dir` | `.../variants/empty_s0.40` |
| img2img, class name | `dir` | `.../variants/classname_s0.40` |
| **img2img + own caption** | `dir` | `.../variants/caption_s0.40` |
| strength sweep 0.2 / 0.4 / 0.6 | `dir` | `.../variants/caption_s0.XX` |

Run each for 1-shot and 5-shot with several seeds; report mean ± 95% CI from `test.py`.

## Extra packages

`diffusers`, `transformers` (probe, captioner, class texts), `accelerate`; optional
`open_clip_torch` for `--encoder biomedclip` in `build_semantic.py`.
