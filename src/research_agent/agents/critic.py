"""Critic: reviews the report and returns a structured Critique."""

from functools import lru_cache

from ..llm import get_llm
from ..prompts import CRITIC_PROMPT
from ..resilience import llm_retrying
from ..schemas import Critique


@lru_cache(maxsize=1)
def get_critic_chain():
    return CRITIC_PROMPT | get_llm().with_structured_output(Critique)


def review_report(report: str) -> Critique:
    result = llm_retrying()(get_critic_chain().invoke, {"report": report})
    return result if isinstance(result, Critique) else Critique.model_validate(result)
