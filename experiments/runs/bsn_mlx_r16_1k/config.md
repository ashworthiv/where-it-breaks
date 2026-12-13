# bsn_mlx_r16_1k (local MLX, $0)
- Data: data/zips/bassoon_v1.zip = 34 clips, 8.6 min (39 sliced, 5 excluded by me), captions reviewed by me 2026-12-11
- Base: SA3 medium-base (rectified flow), trainer: vendor/.../optimized/mlx/scripts/lora_train_mlx.py
- Adapter: dora-rows (official default), rank 16, alpha 16, LR 1e-4, batch 1, 1000 steps, checkpoints + demos every 250
- Prompt config: configs/mlx_prompt_verbatim.json (captions used verbatim)
- Excludes: trainer default (underfit dashboard list)
- Seconds conditioner NOT adapted (--no-conditioner-lora), following the official LoRA doc tip: excluding seconds_total "prevents conditioner hijacking on small datasets" (34 clips is small)
- **Crop length 256 latents (~23.8 s)** instead of the medium default 4096 (~380 s). Every clip is ≤ 215 latents (20 s), so the default padded each step ~19× with silence: about 23 s/step, ~6.5 h for 1,000 steps. Loss is signal-only (masked), so this is a compute setting, not a training-recipe change. Relaunched 2026-12-11 ~11:53 after an aborted first attempt at step 37 (log kept as train_aborted_crop4096.log).
