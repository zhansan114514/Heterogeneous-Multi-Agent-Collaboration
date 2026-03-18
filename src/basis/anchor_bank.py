from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AnchorDefinition:
    name: str
    category: str
    templates: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AnchorBank:
    version: str
    anchors: tuple[AnchorDefinition, ...]

    @property
    def anchor_names(self) -> list[str]:
        return [anchor.name for anchor in self.anchors]


def build_default_anchor_bank() -> AnchorBank:
    anchors = (
        AnchorDefinition("because", "reasoning", ("because", "this is because", "the cause is", "reason:")),
        AnchorDefinition("therefore", "reasoning", ("therefore", "so the answer is", "thus", "final implication:")),
        AnchorDefinition("condition", "reasoning", ("condition", "if this holds", "required condition", "constraint:")),
        AnchorDefinition("compare", "reasoning", ("compare", "we compare", "comparison step", "relative to")),
        AnchorDefinition("subgoal", "reasoning", ("subgoal", "current subgoal", "intermediate objective", "next step focus")),
        AnchorDefinition("verify", "reasoning", ("verify", "double-check", "validation step", "confirm the result")),
        AnchorDefinition("exception", "reasoning", ("exception", "special case", "edge case", "unless")),
        AnchorDefinition("count", "math", ("count", "number of items", "total count", "how many")),
        AnchorDefinition("difference", "math", ("difference", "subtract the values", "gap between", "how much more")),
        AnchorDefinition("ratio", "math", ("ratio", "proportion", "relative rate", "per unit")),
        AnchorDefinition("equation", "math", ("equation", "set up an equation", "formula", "expression:")),
        AnchorDefinition("carry", "math", ("carry", "carry digit", "borrow or carry", "place-value carry")),
        AnchorDefinition("integer", "math", ("integer", "whole number", "integral value", "must be an integer")),
        AnchorDefinition("sort", "math", ("sort", "ordered list", "rank the values", "ascending or descending")),
        AnchorDefinition("evidence_support", "evidence", ("supporting evidence", "this fact supports the answer", "relevant supporting clue", "evidence in favor")),
        AnchorDefinition("evidence_contradict", "evidence", ("contradicting evidence", "this conflicts with the answer", "evidence against", "counter-evidence")),
        AnchorDefinition("irrelevant", "evidence", ("irrelevant detail", "not useful for the answer", "distractor", "ignore this fact")),
        AnchorDefinition("entity", "evidence", ("entity", "person or object", "named item", "target entity")),
        AnchorDefinition("time", "evidence", ("time", "date or year", "temporal clue", "when did it happen")),
        AnchorDefinition("location", "evidence", ("location", "place name", "where did it happen", "venue or city")),
        AnchorDefinition("cause", "evidence", ("cause", "reason it happened", "causal relation", "what caused it")),
        AnchorDefinition("result", "evidence", ("result", "outcome", "what happened in the end", "final effect")),
        AnchorDefinition("candidate_answer", "answer_state", ("candidate answer", "tentative answer", "possible final answer", "proposed output")),
        AnchorDefinition("confidence_high", "answer_state", ("high confidence", "very likely correct", "strong confidence", "confident answer")),
        AnchorDefinition("confidence_low", "answer_state", ("low confidence", "uncertain answer", "needs caution", "not confident")),
        AnchorDefinition("need_check", "answer_state", ("need to check", "requires verification", "should verify", "not final yet")),
        AnchorDefinition("final_step", "answer_state", ("final step", "last reasoning step", "conclude now", "produce the answer")),
        AnchorDefinition("digit_pattern", "tokenizer_robust", ("0 1 2 3", "1, 2, 3", "digit sequence", "numerical pattern")),
        AnchorDefinition("bracket_pattern", "tokenizer_robust", ("( ) [ ]", "parentheses and brackets", "symbol structure", "grouping symbols")),
        AnchorDefinition("compare_symbol", "tokenizer_robust", ("< > =", "comparison symbols", "less greater equal", "inequality markers")),
    )
    return AnchorBank(version="starter_v1", anchors=anchors)
