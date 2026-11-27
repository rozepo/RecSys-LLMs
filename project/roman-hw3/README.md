# Homework 3 · FAR-Trans temporal Encoder
Roman Zenin · IHTFS · HSE LLM4Rec

We test whether Qwen's per-user history-decay choice adds value over fixed exponential decay, and whether exposing exact event ages improves that choice. The course starter at commit `51337032503c56e3a28ef646a24aa016782e1bd3` supplies the four classical methods, eligible universe and scorer.

- Main cohort: deterministic 100 warm users, past-only before 2021-06-01, test [2021-06-01, 2021-07-01), repeat purchases permitted. Empty truth scores zero.
- Fixed decay: choose 7, 30, 90, or 365 on the earlier May validation window. Also report fixed 7 as a diagnostic motivated by HW8.
- Full and masked Qwen: identical event aliases, order, templates and scorer. Replace only numeric prompt ages by JSON null in the masked arm. Both downstream weight functions still use actual historical ages.
- Compare with the course's published TF-IDF CBF and LLM-Rec-inspired Encoder only as external context. These numbers cannot verify a local protocol hash.

## Reproduce

Use Python 3.12 and Apple Silicon Metal. Download [FAR-Trans from Glasgow](https://researchdata.gla.ac.uk/1658/) and extract its CSVs. In this directory:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
snapshot_download('mlx-community/Qwen2.5-0.5B-Instruct-4bit',
                  revision=Path('model_revision.txt').read_text().strip(),
                  local_dir='model',
                  allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'])
PY
python -m unittest -q test_starter
python experiment.py --data /path/to/FAR-Trans --model model --out results
python verify.py --data /path/to/FAR-Trans --out results
```

Choose a fresh output directory for a new run. It contains the exact protocols, prompts and logits, inferred weights, predictions, stage timings, output validation, and worked examples. The public `summary.json` contains aggregate evidence and hashes only. The dataset, model weights and user-level data are kept out of Git.

## July follow-up: repeat purchase ranking

On the deterministic 500-user warm cohorts we select rank-fusion weights on
May and June, then evaluate the frozen settings on the separate July window.
The model fuses direct personal repeat scores, last buy/sell ranks, recent
market demand, content similarity, and popularity. A matched comparison swaps
the fixed half-life for the Qwen choice. Run from this directory using the same
environment and model as above:

```sh
python repeat_followup.py --data /path/to/FAR-Trans --model model --out results/july --users 500
python starter.py run --data-dir /path/to/FAR-Trans --output-dir results/july-starter --cutoff 2021-07-01 --max-users 500
python verify_repeat_followup.py --data /path/to/FAR-Trans --out results/july --starter-out results/july-starter
```

See `repeat_summary.json` for the measured aggregate results, protocol hash,
validation grid and paired uncertainty. Fixed repeat fusion scored 0.0813
versus Latest buy at 0.0799. The descriptive paired interval crossed zero.
