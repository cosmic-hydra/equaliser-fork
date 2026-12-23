"""Self-Refine — Madaan et al. (2023).

Paper: "Self-Refine: Iterative Refinement with Self-Feedback", NeurIPS 2023.
arXiv:2303.17651.

What is implemented: the paper's loop shape — an initial answer, then up to R
refinement rounds where the model sees its own previous attempt and is asked to
correct it. Accuracy is reported per round, so improvement is a curve rather
than a single number, and round 0 is the no-refinement baseline the paper
compares against.

What is not: the paper has the model generate natural-language feedback and
then refine against it. Here the feedback step is folded into the refine
prompt, and the grader is exact match on a verifiable answer. Using a model to
grade would put an unmeasured error rate on the score, so this task does not.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from ..metrics import exact_match
from ..stats import summarise
from ..types import Citation, Example, Score, TaskResult
from .base import Task

ROUNDS = 4

_ITEMS: List[tuple] = [
    ("sr-1", "What is 17 x 3?", "51"),
    ("sr-2", "What is the capital of Australia?", "canberra"),
    ("sr-3", "How many degrees are in the interior angles of a hexagon in total?", "720"),
    ("sr-4", "What is 15% of 240?", "36"),
    ("sr-5", "In what year did the Berlin Wall fall?", "1989"),
    ("sr-6", "What is the square root of 169?", "13"),
]

# Per example: answer at round 0, then the answer that round r converges to.
_ATTEMPTS: Dict[str, List[str]] = {
    "sr-1": ["51", "51", "51", "51"],
    "sr-2": ["Canberra", "Canberra", "Canberra", "Canberra"],
    "sr-3": ["540", "720", "720", "720"],
    "sr-4": ["24", "24", "36", "36"],
    "sr-5": ["1991", "1991", "1991", "1989"],
    "sr-6": ["14", "14", "14", "14"],
}


class SelfRefineTask(Task):
    name = "self-refine"
    paper = Citation(
        title="Self-Refine: Iterative Refinement with Self-Feedback",
        authors="Madaan, Tandon, Gupta, Hallinan, Gao, Wiegreffe, Alon, Dziri, Prabhumoye, Yang, et al.",
        year=2023,
        venue="NeurIPS 2023",
        url="https://arxiv.org/abs/2303.17651",
    )
    metric = "accuracy per refinement round (round 0 = no refinement)"
    description = "Iterative self-correction over 4 rounds; reports the improvement curve."
    requires_samples = 1
    temperature = 0.0

    def examples(self) -> List[Example]:
        return [Example(id=i, input=q, target=a) for i, q, a in _ITEMS]

    def prompt(self, example: Example) -> str:
        return "Answer the question. Give only the answer.\n\nQuestion: %s\nAnswer:" % example.input

    def _refine_prompt(self, example: Example, previous: str) -> str:
        return (
            "Answer the question. Give only the answer.\n\n"
            "Question: %s\n"
            "Your previous answer: %s\n"
            "That answer may be wrong. Check the work, correct the mistake if there is one, "
            "and give the final answer only.\nAnswer:" % (example.input, previous)
        )

    def grade(self, example: Example, samples: Sequence[str]) -> Score:
        correct = exact_match(samples[0], example.target)
        return Score(
            example_id=example.id,
            value=1.0 if correct else 0.0,
            passed=correct,
            detail={"round": 0, "prediction": samples[0], "target": example.target},
        )

    def evaluate(self, model, limit=None, seed: int = 0) -> TaskResult:
        items = self.examples()
        if limit is not None:
            items = items[:limit]
        per_round: Dict[int, List[float]] = {r: [] for r in range(ROUNDS)}
        final_scores: List[Score] = []
        for ex in items:
            previous = ""
            for r in range(ROUNDS):
                request = self.request_for(ex, condition="r%d" % r)
                prompt = self.prompt(ex) if r == 0 else self._refine_prompt(ex, previous)
                request = type(request)(
                    prompt=prompt,
                    n=1,
                    temperature=self.temperature,
                    meta=request.meta,
                )
                samples = model.generate(request)
                previous = samples[0]
                correct = exact_match(previous, ex.target)
                per_round[r].append(1.0 if correct else 0.0)
                if r == ROUNDS - 1:
                    final_scores.append(
                        Score(
                            example_id=ex.id,
                            value=1.0 if correct else 0.0,
                            passed=correct,
                            detail={"round": r, "prediction": previous, "target": ex.target},
                        )
                    )
        curve = [
            dict(summarise(per_round[r], seed=seed), round=r, metric="accuracy")
            for r in range(ROUNDS)
        ]
        final_values = [s.value for s in final_scores]
        result = TaskResult(
            task=self.name,
            model=getattr(model, "name", "unknown"),
            metric=self.metric,
            score=sum(final_values) / len(final_values),
            n=len(final_values),
            scores=final_scores,
        )
        result.extra.update(
            {
                "rounds": ROUNDS,
                "curve": curve,
                "delta_first_to_last": curve[-1]["mean"] - curve[0]["mean"],
                "interval": summarise(final_values, seed=seed),
                "is_fixture": bool(getattr(model, "is_fixture", False)),
                "citation": str(self.paper),
                "note": "Feedback folded into the refine prompt; exact-match grader, no model judge.",
            }
        )
        return result

    def fixture_table(self):
        table = {}
        for ex_id, attempts in _ATTEMPTS.items():
            for r, answer in enumerate(attempts):
                table[(self.name, "r%d" % r, ex_id)] = [answer]
        return table
