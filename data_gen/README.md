# Data generation

1. `01_generate.ipynb` (Colab, T4 GPU): samples 12 solutions per GSM8K question with Qwen2.5-1.5B-Instruct.
2. `02_judge.ipynb` (Colab, T4 GPU): scores the 2 candidate answers per question with Qwen2.5-7B-Instruct in 4-bit.
3. Download `generations.jsonl` and `judgments.jsonl` from `MyDrive/verify-marl/` into `data/`.
4. `python data_gen/build_table.py --data-dir data --version v1` (local, CPU) builds `data/cache_v1.parquet`.

