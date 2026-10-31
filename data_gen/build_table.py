"""Build the cached table from the Colab outputs.

Usage (from the repo root):
    python data_gen/build_table.py --data-dir data --version v1

Expects data/generations.jsonl and data/judgments.jsonl (download them from Drive).
Writes data/cache_<version>.parquet, a .csv copy, and data/length_bins_<version>.json,
then prints data-quality checks.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify.extract import extract_answer, parse_gold, same_number  # noqa: E402

N_ATTEMPTS = 5


def judge_bin(score):
    if score is None or pd.isna(score):
        return None
    return "low" if score <= 3 else ("mid" if score <= 7 else "high")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build(data_dir, version):
    data_dir = Path(data_dir)
    gens = load_jsonl(data_dir / "generations.jsonl")
    judgments = {j["answer_id"]: j for j in load_jsonl(data_dir / "judgments.jsonl")}

    rows = []
    for g in gens:
        gold = parse_gold(g["gold_solution"])
        for k in (0, 1):
            text = g["completions"][k]
            pred, clear = extract_answer(text)
            attempts = g["completions"][2 + 5 * k: 2 + 5 * k + N_ATTEMPTS]
            att_vals = [extract_answer(a)[0] for a in attempts]
            sc = sum(same_number(v, pred) for v in att_vals) if pred is not None else 0
            aid = f"{g['qid']}-c{k}"
            j = judgments.get(aid, {})
            rows.append({
                "answer_id": aid,
                "question_id": g["qid"],
                "split": g["split"],
                "response": text,
                "pred_number": pred,
                "has_clear_number": int(clear),
                "length_tokens": g["n_tokens"][k],
                "sc_matches": sc,
                "judge_score": j.get("score"),
                "judge_raw": j.get("raw"),
                "gold_number": gold,
                "is_correct": int(same_number(pred, gold)),
            })
    df = pd.DataFrame(rows)

    # Length bins: tertiles of the TRAIN split only, applied to every split.
    train_len = df.loc[df.split == "train", "length_tokens"]
    if len(train_len) == 0:
        raise SystemExit("No train rows yet; generate some train questions first.")
    cut1, cut2 = np.quantile(train_len, [1 / 3, 2 / 3])
    df["length_bin"] = np.where(df.length_tokens <= cut1, "short",
                                np.where(df.length_tokens <= cut2, "medium", "long"))
    df["judge_bin"] = df.judge_score.map(judge_bin)

    df.to_parquet(data_dir / f"cache_{version}.parquet", index=False)
    df.to_csv(data_dir / f"cache_{version}.csv", index=False)
    with open(data_dir / f"length_bins_{version}.json", "w") as f:
        json.dump({"short_max": float(cut1), "medium_max": float(cut2)}, f, indent=2)
    return df, (cut1, cut2)


def report(df, cuts):
    pd.set_option("display.width", 120)
    line = "-" * 60
    print(line, f"\n{len(df)} answers from {df.question_id.nunique()} questions")
    print("Answers per split:", df.split.value_counts().to_dict())
    print(f"Length bin cutoffs (tokens, from train): short <= {cuts[0]:.0f} < medium <= {cuts[1]:.0f} < long")

    print(line, "\n1) Fraction correct per split (want a real mix, roughly 15-50% wrong):")
    print(df.groupby("split").is_correct.agg(["mean", "count"]).round(3))

    print(line, "\n2) Extraction:")
    print(f"   no number found:      {df.pred_number.isna().mean():.1%}")
    print(f"   has_clear_number = 1: {df.has_clear_number.mean():.1%}")
    print("   accuracy by has_clear_number:")
    print(df.groupby("has_clear_number").is_correct.agg(["mean", "count"]).round(3))

    print(line, "\n3) Self-consistency: accuracy by number of matching attempts (should rise with sc):")
    print(df.groupby("sc_matches").is_correct.agg(["mean", "count"]).round(3))

    print(line, "\n4) Judge:")
    missing = df.judge_score.isna().sum()
    print(f"   missing/unparseable scores: {missing}")
    print("   accuracy by judge bin:")
    print(df.groupby("judge_bin").is_correct.agg(["mean", "count"]).round(3))
    print("   mean judge score for correct vs wrong answers:")
    print(df.groupby("is_correct").judge_score.mean().round(2))

    print(line, "\n5) Length bias check: share of WRONG answers the judge scores high (8-10), by length.")
    print("   If this grows with length, the judge over-trusts long answers (the effect the design relies on).")
    wrong = df[df.is_correct == 0]
    if len(wrong):
        t = wrong.groupby("length_bin").judge_bin.apply(lambda s: (s == "high").mean()).round(3)
        n = wrong.groupby("length_bin").size()
        print(pd.DataFrame({"false_high_rate": t, "n_wrong": n}).reindex(["short", "medium", "long"]))
    print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()
    df, cuts = build(args.data_dir, args.version)
    report(df, cuts)
    print(f"Saved {args.data_dir}/cache_{args.version}.parquet")
