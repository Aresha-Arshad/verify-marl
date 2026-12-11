# Learning When to Verify

AI graders can be fooled by long, confident answers, and every extra check costs compute. We ask when a check is worth paying for, and who should do it.

Two agents label a small model's GSM8K answers as correct or wrong. The Correctness agent can pay to compare the answer with extra attempts at the same problem (self-consistency). The Reasoning agent can pay for a bigger model's score from 1 to 10 (the judge). They take turns, can pass the answer with a short message, and learn with Q-learning from a shared score: +1 for a correct label, −1 for rejecting a right answer, −1.5 for accepting a wrong one, minus check costs. All model outputs are generated once and saved, so the learning runs on a CPU in minutes. We ran everything twice: with one extra attempt and with five.

## Repo
- `data_gen/`: `01_generate.ipynb` (Qwen2.5-1.5B, 12 solutions per question), `02_judge.ipynb` (Qwen2.5-7B scores), `build_table.py` (one row per answer). The two notebooks need a Colab GPU.
- `verify/extract.py`: reads the final number from a solution; tests are in `tests/`.
- `experiments/03_marl_experiments(v1).ipynb` and `(v5).ipynb`: the environment, agents, baselines and all experiments, with one and five attempts. They differ only in `SC_ATTEMPTS` and `DATA_VERSION`.
- `data/`: generations, judge scores, split, timings and the tables (`cache_v1.parquet`, `cache_v5.parquet`).
- `results/results_k1_test/` and `results/results_k5_test/`: every table and figure from the one- and five-attempt runs (the numbers in the report).

## Run
- **Locally:** `pip install -r requirements.txt`, open notebook 03 from inside `experiments/`, and run all cells.
- **In Colab:** put `data/` contents in `MyDrive/verify-marl/` and the `data_gen/` and `verify/` folders in `MyDrive/verify-marl/code/`.
- **Quick check:** set `QUICK = True` in the first cell.

Each run takes about two minutes on a CPU, and running either notebook reproduces the CSVs in `results/` exactly. Results are saved to `results/` with the version in each CSV name. Figure names don't include the version, so save them before running the other version. The split uses seed 42; training uses seeds 0-4.

**Rebuilding the data** takes a few hours on a Colab T4. Run notebook 01, then 02, then `python data_gen/build_table.py --data-dir data --version v1` (and the same with `v5`).

## Report ↔ code
Notebook 03 sections:

| Notebook 03 section | Report |
|---|---|
| 1–3.5 | data checks: III-B4, Table I, Figs. 5–6 |
| 4 | rewards: III-C3, Table II |
| 5 | game: III-C |
| 6 and 9 | single agent and best-strategy reference: III-D1, III-E5 |
| 7–8 | agents and training: III-E, Algorithm 1 |
| 10 | simple rules: III-D1 |
| 10b | attempt sweep: IV-B, Figs. 3 and 10 |
| 11–12 | main comparison: IV-C, IV-F, Table IV, Figs. 7–9 |
| 13 | messages: IV-D, Figs. 4 and 15 |
| 14 | cost sweep: Figs. 11–12 |
| 15 | ablations: IV-F, Figs. 13–14 |
| 16 | length check: IV-E, Table V |
| 17 | test results: IV-A, Table III |

In the code, "notes" are the report's messages, "exact best" is the best-strategy reference, and "hand rule" is the hand-made rule.

## AI tools
Claude (writing and debugging the notebooks, scripts, tests and this README), ChatGPT (writing and debugging code), Google Colab AI and GitHub Copilot (code suggestions). We reviewed and tested all of it.

## References
See the report. Main sources: Cobbe et al. 2021 (GSM8K), Wang et al. 2023 (self-consistency), Zheng et al. 2023 (LLM-as-a-judge), Matignon et al. 2007 (hysteretic Q-learning), Foerster et al. 2016 (learned communication), Janisch et al. 2020 (costly features).
