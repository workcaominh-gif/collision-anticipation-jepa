# Third-party code, models and data

The code in `src/` and `scripts/` is MIT (see LICENSE). It builds on the following. Licences marked (unverified) were not
checked against the upstream licence text while preparing this repo; check them before reuse.

## Code
- **VideoMAE V2** (OpenGVLab), network definition `modeling_finetune.py` and the ViT-S weights distilled from ViT-g.
  <https://github.com/OpenGVLab/VideoMAEv2>. Not copied into this repo, because no licence file for it was available locally;
  download it yourself and put it in `third_party/` (see README). Licence: (unverified).
- **V-JEPA / V-JEPA 2** (Meta): the training idea only (predict future latents of an EMA target encoder). No code copied.
- **BADAS-Open** (Nexar), Apache-2.0 per its repository: used as a teacher in the earlier distilled student that initialises
  Versions A and A+, and as a comparison. Weights not included. <https://github.com/getnexar/BADAS-Open>

## Data
- **Nexar Dashcam Collision Prediction dataset**, Nexar Open Data License. Required citation:
  Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025,
  https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
  The four clips in `media/clips/` are excerpts of at most 10 s from that dataset. They remain Nexar's. The Nexar logo that
  is visible in the clips is part of the footage.
- Further data used to train **Version A+** (not redistributed here): BDD100K, DrivingDojo, CAP / MM-AU (CC BY-NC 4.0 per the
  authors' release (unverified here)), DADA-2000 (licence not stated by the project), and about 20 h of third-party Vietnamese
  dashcam videos from YouTube. Because of the non-commercial and unclear terms, the Version A+ weights are published for
  research use only (see `release/CHECKPOINTS.md`).
