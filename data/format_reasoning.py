# data/format_reasoning.py
from datasets import load_dataset, Dataset

def to_cot(example):
    q = example.get("question") or example.get("input") or ""
    a = example.get("solution") or example.get("answer") or ""
    return {"text": f"<s>Question: {q}\nSolution: {a}</s>"}

def build_mixed_dataset():
    s1k = load_dataset("simplescaling/s1K-1.1", split="train").map(to_cot).remove_columns(
        [c for c in load_dataset("simplescaling/s1K-1.1", split="train").column_names if c!="text"]
    )
    gsm8k = load_dataset("gsm8k", "main", split="train").map(to_cot).remove_columns(
        [c for c in load_dataset("gsm8k", "main", split="train").column_names if c!="text"]
    )
    # TODO: 일반 텍스트(예: fineweb-edu)와 concat
    mix = Dataset.from_dict({"text": []}).concatenate(s1k).concatenate(gsm8k)
    return mix
