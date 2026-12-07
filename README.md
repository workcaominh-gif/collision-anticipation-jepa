# Collision anticipation from dashcam video, with V-JEPA-style "imagination"

A small video model (VideoMAE V2 ViT-S, 21.9 M parameters, 16 frames = 2 s at 8 fps) that outputs the risk of a collision
in the next moments. Its backbone is improved before the classifier is trained: a predictor learns to forecast the
model's own future latent features (+1 to +3 s, later +1 to +5 s) on unlabelled driving video, in the style of V-JEPA. Version A
does this on Nexar videos only; Version A+ uses a mix of about 123 h from several sources. On the official Nexar test, A+ scores
0.9111 public / 0.9023 private mAP against 0.908 / 0.900 for BADAS-Open, a model about 14 times larger. The gain over our earlier
distilled student is small and its confidence intervals include 0. The repo also contains a negative result: after
fine-tuning on Vietnamese clips the predictor no longer predicts better than "nothing changes".

## Demo

![A+ risk on a held-out Nexar clip](media/demo_aplus_00665.gif)

[Collision clip, mp4](media/demo_aplus_00665.mp4) | [second collision clip](media/demo_aplus_00245.mp4) | [normal driving 1](media/demo_aplus_01333.mp4) | [normal driving 2](media/demo_aplus_02011.mp4)

Risk of Version A+ drawn over four Nexar clips (each at most 10 s) from our own held-out split, not the official test set. The clips were
not picked for their scores: the collision clips warn (risk >= 0.90) at 6.75 s and 6.87 s (marked collision at 8.0 s), the two normal clips peak at 0.19 and 0.03.
Four clips are an illustration, not a result. Made with `scripts/demo_risk.py`. Clips are Nexar's, see NOTICE.md.
A video of the imagination itself (predicted versus actual latents) is not included: the predictor weights are not available locally (see `media/DRIVE_MEDIA_WANTED.txt`).

## Results

Official Nexar test, 1,344 clips, scored once per version with Nexar's grouping (mAP at 0.5, 1.0, 1.5 s before the collision).

| Model | Public mAP | Private mAP | All mAP | AUC |
|---|---|---|---|---|
| BADAS-Open (V-JEPA 2 ViT-L, ~300 M params) [1] | 0.908 | 0.900 | not measured | 0.906 |
| Earlier distilled student (ViT-S, 22 M) [1] | 0.9069 | 0.8997 | 0.9031 | 0.9073 |
| Student + 3-D world model (joint3d), dropped [1] | 0.892 | 0.888 | 0.890 | 0.903 |
| **Version A** (imagination 1-3 s, Nexar only) [1] | 0.9068 | 0.9076 | 0.9072 | 0.9093 |
| **Version A+** (imagination 1-5 s, ~123 h) [1] | 0.9111 | 0.9023 | 0.9072 | 0.9091 |

Caveat: A+ minus the earlier student is +0.004 public [-0.004, +0.012] and +0.003 private [-0.005, +0.009]; both intervals include 0. A minus the earlier student, private, is +0.008 [+0.0004, +0.016]. These are single training runs. The honest reading is "on par with or slightly above BADAS-Open with a much smaller model", not a proven improvement over the earlier student.

Nexar validation (our own held-out clips), AP by warning distance [1]:

| Model | 0.5 s | 1.0 s | 1.5 s | 2.0 s | 2.5 s | 3.0 s | mAP | False alarms at threshold 0.7 |
|---|---|---|---|---|---|---|---|---|
| Earlier student | 0.969 | 0.928 | 0.834 | 0.733 | 0.650 | 0.602 | 0.910 | 18.0% |
| A | 0.979 | 0.943 | 0.857 | 0.757 | 0.689 | 0.640 | 0.926 | 12.7% |
| A+ | 0.979 | 0.949 | 0.872 | 0.769 | 0.695 | 0.647 | 0.933 | 14.0% |

Imagination quality: error reduction of the predicted future latent against the copy-last baseline ("nothing changes"), 240 held-out videos [1]:

| | +1 s | +2 s | +3 s | +4 s | +5 s |
|---|---|---|---|---|---|
| A | +20% | +35% | +42% | n/a | n/a |
| A+ | +24% | +40% | +49% | +50% | +50% |

Drift study (Vietnamese test clips, 391 clips, 5 December 2026), same A+ predictor fed by two encoders [2]:

| Encoder | +1 s | +2 s | +3 s |
|---|---|---|---|
| A+ | +10.6% | +17.4% | +18.9% |
| Arm 1 (A+ fine-tuned on Vietnamese data) | -22% | -17% | -20% |

Event recall at 0.5 / 1 / 2 false alerts per hour, AP and lead time: the evaluation code is in `src/fcw/danger/recall_eval.py`,
but it runs on Vietnamese clips and its result files were not on disk when this repo was prepared. Recall at these budgets for A+ on Nexar: **not measured**.
Lead time at risk >= 0.9 for the earlier models is in `docs/fcw_evolution.md` (Vietnamese validation, not A+).

Earlier variants (18-20 November), from the evolution notes [3]: the 3-second-horizon label model "h3n" warned 2.37 s ahead (1.37 s before) with AP 0.889 but false alarms rose from 13% to 31%. The `jepa_h3n` and `jepa_alert` variants (JEPA pretraining against the frozen V-JEPA 2 features of BADAS-Open, then a 3-second-horizon or alert-time fine-tune) were superseded by A and A+; their official-test numbers are not measured here.

Sources (paths in the private research repo it was extracted from):
1. `docs/SUMMARY_2026-11-28.md`, sections 1 to 3 (written in Vietnamese).
2. Notes of 5 December 2026 on `eval/fcw/kdvn_aug/jepa_viz.py` output (`jepa_stats.json`, not on disk; numbers taken from the notes) (unverified against the raw file).
3. `docs/fcw_evolution.md` (copied to `docs/`).
Paired-difference intervals: `docs/sol_review_2026-12-01.md` independently re-read the stored A+ numbers (0.9111 / 0.9023, both intervals include zero).

## What worked, what failed

- Worked: imagination pretraining raised the validation AP at long horizons (2.5 s: 0.650 to 0.695; 3.0 s: 0.602 to 0.647) and lowered false alarms at 0.7 (18.0% to 14.0%). On the official test (which only scores 0.5-1.5 s) the gain is within noise.
- Worked: the predictor beats copy-last by 24 / 40 / 49% at +1 / +2 / +3 s on held-out Nexar videos, so it learns something beyond persistence.
- Did not work: adding a 3-D world model to the student (joint3d, 0.892 / 0.888) was worse and was dropped.
- Did not work: pixel-level masked pretraining (VideoMAE style, 9.8 k clips) gave no gain at this scale and was stopped.
- Did not work: keeping imagination through Vietnamese fine-tuning. The supervised fine-tune moves the encoder's latent space away from the one the predictor was trained for. The A+ encoder still beats copy-last on Vietnamese clips (+10.6 / +17.4 / +18.9%), the fine-tuned Arm 1 encoder does not (-22 / -17 / -20%). Fix, not tried: keep a JEPA loss during fine-tuning or refit the predictor.
- The first JEPA version used the frozen V-JEPA 2 features of BADAS-Open as targets, so a teacher was involved; `fcw_jepa_self.py` replaced it with an EMA copy of the student itself (no outside teacher in the imagination stage).

## How it works

```mermaid
flowchart LR
    V[unlabelled driving video] --> E[ViT-S encoder, 16 frames]
    E --> C[64 context tokens]
    C --> P[4-layer predictor + horizon embedding]
    P --> F[predicted tokens at +1..+5 s]
    V2[window ending h s later] --> T[EMA copy of encoder, stop-grad]
    T --> L[smooth-L1 loss]
    F --> L
    E --> H[crash head: fine-tune on labelled Nexar clips]
```

Stage 1 (`fcw_jepa_self.py pretrain`): context = the student's tokens for a 16-frame window pooled to 4 x 4 x 4 = 64 tokens of 384 dims; target = the EMA encoder on the window that ends h seconds later; a small anchor keeps present tokens near the initial student. Gate: the predictor must beat copy-last by at least 10% at +1 s on held-out videos.
Stage 2 (`stage2`, modes R1 to R4): a risk head over current plus predicted tokens, with time-horizon losses; audits with reversed, shuffled and zeroed predictor tokens.
Other files: `fcw_student.py` (model, frame cache, labels, official scoring), `fcw_jepa.py` (first version with frozen V-JEPA 2 targets), `fcw_horizon_*.py` (per-horizon "collision within 1 to 5 s" heads on frozen A+ features), `decode_long.py`, `danger/recall_eval.py`, `drift/jepa_viz.py` (drift study; needs private Vietnamese data and the Arm 1 checkpoint, not runnable from this repo).

## How to run

```bash
pip install -r requirements.txt
# VideoMAE V2 network definition (not redistributed here, see NOTICE.md):
curl -L https://raw.githubusercontent.com/OpenGVLab/VideoMAEv2/master/models/modeling_finetune.py -o third_party/modeling_finetune.py   # URL path unverified; or copy the file from the VideoMAEv2 repo
# put versionAplus_fp16.pt (see release/CHECKPOINTS.md) into release/
python scripts/demo_risk.py --weights release/versionAplus_fp16.pt --code-dir third_party \
    --clip media/clips/clip_00665.mp4 --event 8.0 --alert 6.256 --out out.mp4
# make a slim fp16 file from a training checkpoint and verify it
python scripts/slim_checkpoint.py --src versionAplus_final.pt --dst release/versionAplus_fp16.pt
# training (needs the Nexar dataset in data/nexar_raw, data/split.json; GPU box)
python src/fcw/decode_long.py
python src/fcw/fcw_jepa_self.py pretrain --init student.pt --out work/jepa
python src/fcw/fcw_jepa_self.py stage2 --init work/jepa/student_stage1.pt --pred work/jepa/pred_stage1.pt --mode R3 --seed 0 --out work/jepa
```

The paths in the training scripts were rewritten from the original GPU boxes to relative `data/`, `work/`, `third_party/`; the
training scripts were not re-run after the rewrite (unverified). The checkpoint slimming and demo were run and checked.

## Checkpoints

See `release/CHECKPOINTS.md`: Version A (publishable with Nexar attribution), Version A+ (non-commercial, research only), and the Core ML package (not in git).

## Data and licences

Nexar Dashcam Collision Prediction dataset (Nexar Open Data License, citation in NOTICE.md); BADAS-Open (Apache-2.0) as teacher in the lineage; Version A+ also used BDD100K, DrivingDojo, CAP / MM-AU, DADA-2000 and about 20 h of third-party Vietnamese YouTube dashcam video that is not redistributed. Details in NOTICE.md.

## Limitations

- One training run per version; official-test differences are inside the confidence intervals.
- The official test scores only 0.5-1.5 s before the collision, so it cannot show the 2-3 s benefit.
- Version A and A+ start from a student that was distilled from BADAS-Open.
- No event recall at fixed false-alert budgets for A+ on Nexar; real-drive false alerts per hour not measured for A+ in this repo.
- Imagination is measured on latents against copy-last, not on pixels.
- Training scripts are extracted from a research codebase and carry its structure; they were not re-run end to end.

## Citation of work built on

- Assran et al., V-JEPA 2, 2025, <https://arxiv.org/abs/2506.09985>; Bardes et al., V-JEPA, 2024.
- Wang et al., VideoMAE V2, CVPR 2023, <https://arxiv.org/abs/2303.16727>.
- Nexar, BADAS, 2025, <https://arxiv.org/abs/2510.14876>; BADAS-Open <https://github.com/getnexar/BADAS-Open>.
- Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
