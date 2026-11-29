# DPO on the final SFT checkpoints (v1, v2, v3)

| Config | Base | Data |
|---|---|---|
| dpo-sft-v1-rm-dolci-safety.yaml | final SFT v1 | RM + Dolci + safety |
| dpo-sft-v2-rm-dolci-safety.yaml | final SFT v2 | RM + Dolci + safety |
| dpo-sft-v3-rm-dolci-safety.yaml | final SFT v3 | RM + Dolci + safety |
| dpo-sft-v3-rm-dolci-safety-antidegen.yaml | final SFT v3 | RM + Dolci + safety + anti-degeneration |

Hyperparameters, cluster settings and 4x4 GPUs are as in DPO-ablation-sft-no-think (lr 1e-6, beta 0.01, sigmoid, 1 epoch, 16k).

**Before submitting:** replace `PLACEHOLDERs` (model, tokenizer, chat_template) with the real checkpoint paths.

Data under `/gpfs/projects/ehpc533/users/hannan/data`:
- RM: `prelude-reward-modeling-dpo/2_hard_tau0.2/preferences_dpo_decontam.parquet` (65,824 pairs; 7,381 eval-prompt overlaps removed)
- Dolci: `Dolci-Instruct-DPO-translated/en_decontam/` (246,146 pairs; 69 removed)
- Safety: `safety-offpolicy/wgm_preferences_dpo.parquet` (5,000 WildGuardMix pairs, half harmful / half benign, none in Dolci)
- Anti-degeneration: `anti-degeneration/preferences_dpo_decontam.parquet` (2,944 on-policy pairs from sft-ablation-run3-no-instruct step-42000)
