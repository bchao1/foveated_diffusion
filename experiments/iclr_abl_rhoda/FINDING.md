# ICLR 2027 architecture ablations: results on Rhoda (2026-11-07)

## Question

The rebuttal must show what the two foveation parts add. Phase-aligned RoPE is the first part, and resolution embedding is the second. Each ablation changes one part, retrains the same LoRA, and scores it in the Table 1 setting.

## Result

Every arm has 10,000 scored images. One PNG of `abl_rope_standard` was truncated in S3. We regenerated it and rescored the arm on all 10,000 images. Only ImageReward changed, from 0.9658 to 0.9657.

| Arm | FID ↓ | pFID ↓ | MUSIQ ↑ | CLIP-IQA ↑ | ImageReward ↑ | HPSv2.1 ↑ | HPSv3 ↑ | CLIP-IQA+ ↑ | TOPIQ-NR ↑ | LAION-Aes ↑ | CLIPScore ↑ | NIQE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference (phase-aligned RoPE) | 11.63 | 17.52 | 62.29 | **0.5982** | 0.9621 | 0.2781 | 11.898 | **0.6242** | 0.4790 | 5.544 | 0.8568 | 4.433 |
| Standard RoPE, HR grid | 11.76 | 17.54 | **62.44** | 0.5929 | **0.9657** | **0.2792** | **11.989** | 0.6220 | **0.4828** | **5.559** | **0.8575** | **4.366** |
| LR-grid RoPE | **11.44** | **17.27** | 61.92 | 0.5938 | 0.9392 | 0.2764 | 11.712 | 0.6186 | 0.4800 | 5.531 | 0.8555 | 4.414 |
| + resolution embedding | 12.52 | 18.45 | 61.52 | 0.5894 | 0.8836 | 0.2760 | 11.642 | 0.6190 | 0.4699 | 5.540 | 0.8512 | 4.513 |

The best value in each column is in bold. `table/table.png` is the same table in LaTeX, with the best value in bold and the second best underlined (`rhoda_scripts/iclr_abl_latex.py`). FID and pFID use the `aesthetic_test10k` statistics (clean mode, 1024 px). The other metrics are means over the images.

### Paired differences against the reference

Each image has the same prompt, seed, and mask center in every arm. So we compare each arm to the reference image by image. The script `rhoda_scripts/iclr_abl_paired.py` gives the mean difference and a 95% bootstrap interval (2,000 resamples).

| Metric | Standard RoPE | LR-grid RoPE | + resolution embedding |
|---|---:|---:|---:|
| MUSIQ | +0.15 [+0.08, +0.22] | −0.36 [−0.44, −0.29] | −0.77 [−0.84, −0.69] |
| ImageReward | +0.004 [−0.004, +0.011] | −0.023 [−0.031, −0.015] | −0.079 [−0.087, −0.070] |
| HPSv2.1 | +0.0010 [+0.0008, +0.0013] | −0.0018 [−0.0020, −0.0015] | −0.0022 [−0.0024, −0.0019] |
| HPSv3 | +0.09 [+0.06, +0.12] | −0.19 [−0.22, −0.16] | −0.26 [−0.29, −0.22] |
| CLIP-IQA | −0.0053 [−0.0063, −0.0042] | −0.0044 [−0.0054, −0.0034] | −0.0088 [−0.0098, −0.0078] |

A positive value means that the arm scores higher than the reference. The intervals are narrow, but most differences are small, under 1% of the metric value. FID has no interval, because the run did not measure its noise.

### Images

1. `trained_fovea_crops.png` shows 8 test prompts, one row each. The columns are the 4 trained arms. Each tile is a 448 × 448 crop at 1:1 pixels around the fovea center. The red circle is the r = 0.25 mask, with a radius of 181 px. All 4 arms give a sharp fovea. The layout of the scene changes between arms, but no arm shows the blur of the untrained model.
2. `contact_sheet_10.png` shows 10 random test prompts (seed 0), one row each, as full images at 420 px. The columns are the 4 trained arms, and the red circle is the fovea mask. The arms give the same scene for most prompts. The layout and the object count change between arms, for example the number of sheep in row 5.
3. `untrained_rope_fovea_crops.png` shows the same crops for the base model with no LoRA. Standard RoPE is blurry there, and LR-grid RoPE has a soft fovea.

## Interpretation

1. After 10k steps of LoRA training, standard RoPE on the HR grid matches the reference, or is slightly better, on all whole-image metrics. Its FID is 0.13 higher. The blur that standard RoPE shows without training goes away with training. So the whole-image metrics do not show an advantage for phase-aligned RoPE after training. The code explains part of this. For fovea queries and text queries, the two arms compute the same attention: HR-grid phases on all keys. They differ only for periphery (LR) queries. Phase-aligned RoPE gives those queries LR-grid phases and 1 of every 4 fovea keys. Standard RoPE gives them HR-grid phases and all keys, with a half-token offset that the LoRA can learn.
2. LR-grid RoPE gives the best FID (11.44) and pFID (17.27). It is slightly below the reference on the learned quality scores (ImageReward −0.023, HPSv3 −0.19).
3. Adding the resolution embedding makes every metric worse except LAION-Aes, which does not change. FID goes up by 0.89, and ImageReward goes down by 0.079. This is the largest gap in the table. The data supports leaving the embedding out of the method.
4. The metrics score the whole 1024 px image. The fovea covers about 10% of the image area. So these numbers mostly measure the low-resolution periphery, not the fovea. A claim about fovea quality needs a metric on fovea crops.
5. One seed and one training run per arm. A difference this small can change sign with a new training seed. We did not measure that.
6. The `dit_time_s` column in the metadata is not a valid speed comparison. The eval jobs shared nodes and GPUs with other jobs.

## What the run does not show

1. It does not compare to the Table 1 numbers of the paper. Table 1 uses a 15k-step model, and these arms use 10k steps.
2. It does not check the mask centers against the Table 1 files on apollo. Here, all 4 arms have the same `center_x` and `center_y` for every image, the same prompts, and 10,000 unique rows.

## Method

1. Training: `rhoda_scripts/chain.sh` ran `train_job.sh` for `ref_fov`, `abl_rope_standard`, `abl_rope_lr`, and `abl_res_embed`. Each job used 8 dedicated B200 GPUs. The flags come from `marlowe_scripts/ablation_env.sh`. The model is FLUX.2-klein-base-4B with LoRA rank 32. Training uses 10k steps, batch 8, and Aesthetic-Train-V2. The wandb runs are in project `flux2-training`, with names `<arm>_rhoda`. Each job made sure that the checkpoint metadata shows the right `rope_mode` and `resolution_embedding`. The launch files `launch_<job>.txt` show the same commit and the same 34 flags for all 4 arms, except `--rope_mode` and `--resolution_embedding`. All arms train for the same 10k steps on the same 80k samples. The wall time is not the same. The two arms with phase-aligned RoPE run two attention passes, at 1.36 to 1.47 steps/s (1 h 54 min to 2 h 03 min). The two arms with joint attention run at 2.11 to 2.14 steps/s (1 h 18 min).
2. Generation: `rhoda_scripts/supervise_eval.py` split each arm into 16 shards and ran `eval_shard_job_v2.sh`. The setting is `ours`, `circular:0.25`, and random centers with seed 42 on the 10k prompts of `metadata_test.csv`. Sampling uses the base model, 50 steps, and CFG 4.0 at 1024 px. Every image uses `--seed 42`, so the shard count does not change any image.
3. Scoring: `rhoda_scripts/iqa_arm_job.sh` ran `/home/bchao/bulk/code/iqa_suite/iqa.sh` with `--fid_stats_name aesthetic_test10k`.
4. Table: `python -I rhoda_scripts/iclr_abl_table.py`. Paired intervals: `python -I rhoda_scripts/iclr_abl_paired.py`. Crops: `python -I rhoda_scripts/trained_fovea_crops.py <out.png> --images 0,1,2,3,4,5,6,7`.

## Data

1. Scores: `raw/results/iclr_abl/<arm>/circular_r0.25_randcenter42/ours/iqa_results/`. The old 9,999-image scores of `abl_rope_standard` are in its `scored_9999_images/` folder.
2. PNGs: `s3://ext-research/bchao/foveated_diffusion/results/iclr_abl/<arm>/shard_<i>/`.
3. Overnight log: `raw/logs/overnight_status.md`.

## Links

1. Handoff: `marlowe_scripts/ICLR2027_ABLATIONS.md`, sections 7 and 8.
2. Rebuttal placeholders: `iclr_2027_rebuttal/rebuttal_v5.md` (7R3o Q3 and qyyd Q1).
