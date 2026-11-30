# Learning When to Verify

Our COMP 5801 project (Aresha Arshad and Adhri Paul).

## What this is about

Chatbots are often trained on labels produced by another AI instead of by people. The problem is that the AI grader can be fooled: a long, confident answer often gets a high score even when it's wrong. You can check answers more carefully, but every check costs compute.

So we asked a simple question: for each answer, is an extra check worth paying for, and who should do it?

We set up two agents that label math answers as correct or wrong. One of them (the Correctness agent) can re-run the problem with the same model and see whether it gets the same number. That's self-consistency. The other (the Reasoning agent) can ask a bigger model to score the answer from 1 to 10. They take turns, can pass the answer to each other with a short note, and learn with Q-learning from a shared score: +1 for a correct label, −1 for rejecting a correct answer, −1.5 for accepting a wrong one, minus whatever their checks cost.

We don't train any language model. All the model outputs are generated once and saved, so the agents can practise on them as often as they like, and the learning part runs on a laptop in a few minutes.

## What's in the repo

- `data_gen/` builds the data. `01_generate.ipynb` gets Qwen2.5-1.5B to write 12 solutions for each GSM8K question, `02_judge.ipynb` gets Qwen2.5-7B to score the candidate answers, and `build_table.py` puts everything into one table. The two notebooks need a Colab GPU.
- `verify/extract.py` pulls the final number out of a solution (things like `\boxed{1,200}` or "the answer is $18"). `tests/` has the test cases for it.
- `experiments/03_marl_experiments(v1).ipynb` is the main notebook: the environment, the agents, the baselines and every experiment. The saved copy is our final run with 1 self-consistency attempt. `03_marl_experiments(v5).ipynb` is the same notebook run with 5 attempts, which we use for comparison.
- `data/` has the generated solutions, the judge scores, our train/validation/test split and the final table (`cache_v1.parquet`).
- `results/` has the tables and figures from each run.

## Running it

If you just want to re-run the experiments, you don't need a GPU, since the data is already here. Install the packages with `pip install -r requirements.txt`, open `experiments/03_marl_experiments(v1).ipynb` in Jupyter or Colab, and run all cells. The main settings are in the first cell. In Colab, the notebook expects the data in `MyDrive/verify-marl`.

Rebuilding the data from scratch takes a few hours on a free Colab T4: run notebook 01, then 02, then `python data_gen/build_table.py --data-dir data --version v1`.

## The data

We used 500 GSM8K questions: 300 for training and 75 for validation (both from GSM8K's training split), and 125 for testing (from its test split). Each question has two candidate answers to label, giving 600, 150 and 250 answers.

The check prices come from how long each check actually took on the GPU. One extra attempt costs 0.02 and one judge call costs 0.031. We'd originally assumed the judge would be the expensive one, but it turned out to be about three times cheaper than a full five-attempt self-consistency check.

## What we found

- The judge really does over-trust long answers, which is the same problem the HRLAIF paper describes.
- A second opinion only pays off when the first check is weak. With five self-consistency attempts, the judge almost never changes a decision. With one attempt, adding the judge improves the reward by about 0.13 on validation.
- When the judge does matter, the two agents work well together. On validation, the team scored 0.655, compared with 0.560 and 0.506 for either agent alone, and about the same as a single agent that sees everything (0.663). They also came up with their own routine: ask the judge first, and if it's unsure, ask the teammate to check. Letting them invent their own notes didn't clearly beat fixed notes or no notes, and hysteretic Q-learning didn't help.
- The test set didn't go the way validation did. The test questions turned out to be harder for the model (53% of answers correct, against 75% in training), and on them every method that used the judge did worse than plain self-consistency (test reward 0.668). Our best guess is that the judge's soft spot for convincing-looking answers hurts more when wrong answers are common. The team still beat judge-only labeling, which is basically standard RLAIF: 82% accuracy against 77%, and fewer wrong answers accepted. The test set is small (250 answers), though, so a lot of the differences fall within the error bars.

## AI tools

We used Claude (Anthropic) to help write the data notebooks, `extract.py`, `build_table.py`, the tests, notebook 03 and this README. The environment in notebook 03 is based on an earlier notebook by Adhri.

## References

Li et al. 2024 (HRLAIF); Cobbe et al. 2021 (GSM8K); Qwen Team 2024 (Qwen2.5); Wang et al. 2023 (self-consistency); Zheng et al. 2023 (LLM-as-a-judge); Albrecht, Christianos and Schäfer 2024 (Multi-Agent Reinforcement Learning); Matignon et al. 2007 (hysteretic Q-learning); Foerster et al. 2016 (learning to communicate); Janisch, Pevný and Lisý 2019 (classification with costly features).
