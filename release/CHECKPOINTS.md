# Checkpoints

Weights are not in git. Two weights-only fp16 state_dicts were prepared in `release/` (gitignored) with
`scripts/slim_checkpoint.py`. Each was loaded back into the repo's own `fcw_student.Student` and gave the same risk as the
fp32 original on one fixed random input (|difference| 7.6e-06 for A, 6.7e-06 for A+; tolerance 1e-3).
Model: VideoMAE V2 ViT-S (21.9 M parameters), input 16 frames at 8 fps, 224 x 224 squash, one output logit (collision risk = sigmoid).
Keys are prefixed `net.` (the `Student` wrapper); load with `Student(...).load_state_dict(sd)`.

| Name | Local source (private research repo) | Source size | Slim file | Slim size | sha256 of slim file | Publish? |
|---|---|---|---|---|---|---|
| Version A (Nexar only data) | `eval/fcw/ckpt_local/versionA_final.pt`, sha256 `c30b18779e6c61361c77f64d4791eca50fa4e7346f593545cf7889f8735f6387` | 87,573,177 B | `release/versionA_fp16.pt` | 43,810,923 B | `11e5c9882d9638b683a88eb646b3b40f76596309c4b8748948549242705befc9` | Yes, with Nexar attribution. Caveat below. |
| Version A+ (multi-source pretraining) | `eval/fcw/ckpt_local/versionAplus_final.pt`, sha256 `48f362c1528671e1b4dd5812e0d3e4f5acd4b52f3af80ce3fa4e1aec51475083` | 87,573,177 B | `release/versionAplus_fp16.pt` | 43,811,595 B | `4f3421c2029d8baa7defab3644ebf25c36bd195c555bb1b0673e35788da0ba34` | Yes, but **non-commercial, research use only** |

Caveats
- Version A saw only Nexar videos during imagination pretraining and fine-tuning, but it was initialised from an earlier
  student that had been distilled from BADAS-Open (Apache-2.0) and pretrained against BADAS-Open's V-JEPA 2 features. Its lineage is therefore
  not "Nexar only, no teacher".
- Version A+ imagination pretraining used about 123 h of video: Nexar (7.1 h), BDD100K (31.2 h), DrivingDojo (4.4 h + 12.2 h),
  CAP / MM-AU (22.8 h, CC BY-NC 4.0 per the authors (unverified here)), DADA-2000 (5.5 h, licence not stated) and about 20 h of
  Vietnamese dashcam videos taken from YouTube (third-party, not redistributed). Treat the weights as non-commercial, research only.
- The predictor that produces the "imagined" latents (`pred_stage1.pt`, 23.5 MB) and the encoder checkpoint of the
  imagination stage (`student_stage1.pt`) are on a cloud drive only, not on this Mac. They are listed in `DRIVE_CHECKPOINTS_WANTED.txt` (`vast_final_2026-11-28/{aplus,prod}/`, the final run of 28 November) and will be added to the GitHub Release as fp16 files.
  The two files above are the final classifiers (crash head), which is what scores the Nexar test.

On-device artefact (not copied into git, not published here)
- `student_vits_versionAplus_224x8_last_fp16.mlpackage` (Core ML, fp16, 224 x 224, 8 frames, directory of 42 MB) from the iOS app's model folder.
  Zipped with `zip -r -X`: 40,903,333 B, sha256 `54bd6abb9754c258c47c9e721b61d3fbcc11d1e22b37f5924811e19cb7857c25`
  (the zip hash depends on file timestamps; it identifies this one zip only). Same licence caveats as Version A+.
  The private notes record a Core ML versus PyTorch difference of 0.008 in risk for the A+ export.
