"""LLM-as-a-judge (G-Eval style) with Gemini.

The judge sees the article and up to four anonymous summaries per request and scores each
one from 0 to 100 on five criteria.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable
from importlib.resources import files

import pandas as pd
from tqdm import tqdm

CRITERIA = ["Relevance", "Coherence", "Consistency", "Fluency", "Entity_Precision"]
SUMMARIES_PER_REQUEST = 4

# prompt -> {criterion: one score per summary}
Judge = Callable[[str], dict[str, list[int]]]


def gemini_judge(model: str = "gemini-3.1-flash-lite") -> Judge:
    from google import genai
    from google.genai import types
    from pydantic import create_model

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("set the GEMINI_API_KEY environment variable first")
    client = genai.Client(api_key=api_key)
    schema = create_model("Scores", **{name: (list[int], ...) for name in CRITERIA})

    def judge(prompt: str) -> dict[str, list[int]]:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json", response_schema=schema, temperature=0.0
            ),
        )
        return json.loads(response.text)

    return judge


def run_judge(
    frame: pd.DataFrame,
    systems: list[str],
    judge: Judge,
    num_samples: int = 100,
    seed: int = 42,
    pause: float = 4.0,
    retries: int = 3,
) -> pd.DataFrame:
    """Score ``systems`` (columns of ``frame``) on the same random articles.

    Returns one row per article, system and criterion. A request that keeps failing leaves
    its scores out; it is never replaced by a made-up value.
    """
    rows = random.Random(seed).sample(range(len(frame)), min(num_samples, len(frame)))
    records, failures = [], 0
    for row in tqdm(rows, desc="judge"):
        for start in range(0, len(systems), SUMMARIES_PER_REQUEST):
            group = systems[start : start + SUMMARIES_PER_REQUEST]
            prompt = build_prompt(frame["source"].iloc[row], [frame[s].iloc[row] for s in group])
            scores = _ask(judge, prompt, len(group), retries, pause)
            if scores is None:
                failures += 1
                continue
            records += [
                {"row": row, "system": system, "criterion": name, "score": scores[name][i]}
                for i, system in enumerate(group)
                for name in CRITERIA
            ]
            time.sleep(pause)  # stay below the request limit of the free tier
    if failures:
        print(f"warning: {failures} request(s) failed; their scores are missing from the mean")
    return pd.DataFrame(records, columns=["row", "system", "criterion", "score"])


def summarize_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean score per system and criterion, plus how many articles were scored."""
    table = scores.pivot_table(index="system", columns="criterion", values="score", sort=False)
    table["Articles"] = scores.groupby("system")["row"].nunique()
    return table


def build_prompt(document: str, summaries: list[str]) -> str:
    template = files("vnsum.evaluation").joinpath("judge_prompt.txt").read_text("utf-8")
    listed = "\n\n".join(f"Bản tóm tắt {i}:\n{text}" for i, text in enumerate(summaries, 1))
    return (
        template.replace("{count}", str(len(summaries)))
        .replace("{summaries}", listed)
        .replace("{document}", document)
    )


def _ask(
    judge: Judge, prompt: str, count: int, retries: int, pause: float
) -> dict[str, list[int]] | None:
    for attempt in range(retries):
        try:
            scores = judge(prompt)
            if all(len(scores[name]) == count for name in CRITERIA):
                return scores
            problem = "wrong number of scores"
        except Exception as error:  # network, quota or JSON errors: all worth a retry
            problem = f"{type(error).__name__}: {error}"
        tqdm.write(f"judge attempt {attempt + 1}/{retries} failed: {problem}")
        time.sleep(pause * (attempt + 1))
    return None
