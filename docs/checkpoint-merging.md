# Checkpoint merging

Merge compatible local BF16 inference exports into a linear weighted checkpoint
on a Linux CPU host. Use an existing post-training Python environment with
PyTorch, NumPy, and `safetensors`; no GPU allocation is needed.

## Example: 55 / 25 / 20

```bash
python scripts/merge_checkpoints.py \
  --component /path/to/cooldown-safety-export 0.55 \
  --component /path/to/cooldown-short-export 0.25 \
  --component /path/to/cooldown-long-export 0.20 \
  --output /path/to/merged-cooldown-export
```

## Inputs and output

- **`--component PATH WEIGHT`** (repeat two or more times): distinct local BF16
  inference exports with top-level `.safetensors` files and complete config and
  tokenizer files. Weights must be positive and sum to `1.0`. Components are
  accumulated in FP32 in the order listed, then cast to BF16.
- **`--output PATH`**: a fresh destination. The result contains BF16 shards
  (`--max-shard-bytes`, default 5 GB), their index, shared tokenizer/template and
  generation files, and `merge_manifest.json` with input/output inventories.
  Model cards and licence files are recorded in the parent inventories; prepare
  the appropriate release metadata separately.

Every field in `config.json`, including `rms_norm_eps` and `_name_or_path`, must
match across inputs. Tokenizer, chat-template and generation sidecars must also
match. Existing destinations are never overwritten. Bind inference exports;
optimizer/training checkpoints are not merge inputs.
Allow host RAM for the output-shard target plus several copies of the largest
tensor. Unknown export files are rejected, so required sidecars cannot be lost.

## Recovering from errors

- **Config or sidecar mismatch:** check the reported fields and confirm the
  intended exports. Resolve and re-audit differences before retrying; do not
  change a scientific setting merely to pass the check.
- **Destination exists:** choose a fresh `--output` path.
- **Failure during merge:** the requested output remains untouched. Inspect the
  retained `.<output-name>.merge-*` staging directory reported in the error and
  its `merge_failed.json`, when available. Fix the cause, remove that failed
  staging directory to reclaim space, and rerun.
