"""Plan exact shared prefixes from the token sequences recorded during rollout."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TypedDict


class _Turn(TypedDict):
    prompt_ids: list[int]
    action_ids: list[int]
    old_logprobs: list[float]


@dataclass
class PrefixSegment:
    input_ids: list[int]
    action_positions: list[int]
    action_ids: list[int]
    old_logprobs: list[float]


def plan_prefix_segments(turns: Iterable[_Turn], *, merge: bool) -> Iterator[PrefixSegment]:
    """Yield causal sequences and the positions that predict the recorded actions."""
    segment = None
    for turn in turns:
        prompt_ids = turn["prompt_ids"]
        action_ids = turn["action_ids"]
        old_logprobs = turn["old_logprobs"]
        if not prompt_ids or not action_ids or len(action_ids) != len(old_logprobs):
            raise ValueError("Each turn needs prompt tokens and a logprob for every action token")

        input_ids = prompt_ids + action_ids
        if merge and segment is not None and (
            prompt_ids[: len(segment.input_ids)] == segment.input_ids
        ):
            segment.input_ids = input_ids
        else:
            if segment is not None:
                yield segment
            segment = PrefixSegment(input_ids, [], [], [])

        # The hidden state immediately before each action token predicts that token.
        first = len(prompt_ids) - 1
        segment.action_positions.extend(range(first, first + len(action_ids)))
        segment.action_ids.extend(action_ids)
        segment.old_logprobs.extend(old_logprobs)

    if segment is not None:
        yield segment
