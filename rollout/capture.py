"""Collect complete sampled turns without re-tokenizing the agent conversation."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
import math
from typing import Awaitable, Callable


@dataclass
class EpisodeCapture:
    seed: int
    model: str
    max_completion_tokens: int | None = None
    turns: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    calls: int = 0
    tool_calls: int = 0
    sandbox_session_id: str | None = None
    verify_policy: Callable[[], Awaitable[None]] | None = None


active_episode: ContextVar[EpisodeCapture | None] = ContextVar("lambda_rollout_episode", default=None)


class Turn:
    def __init__(self):
        self.prompt_ids = None
        self.ids = []
        self.logprobs = []
        self.tool_indices = set()
        self.finish_reason = None

    def observe(self, chunk):
        prompt_ids = getattr(chunk, "prompt_token_ids", None)
        if prompt_ids is not None:
            if self.prompt_ids is not None and self.prompt_ids != prompt_ids:
                raise ValueError("Conflicting prompt token IDs in a vLLM turn")
            self.prompt_ids = prompt_ids
        for choice in chunk.choices:
            if choice.index != 0:
                raise ValueError("LAMBDA needs one completion per vLLM request")
            self.finish_reason = choice.finish_reason or self.finish_reason
            for call in getattr(choice.delta, "tool_calls", None) or ():
                self.tool_indices.add(call.index)
            ids = getattr(choice, "token_ids", None) or []
            entries = getattr(choice.logprobs, "content", None) or []
            if len(ids) != len(entries):
                raise ValueError("vLLM action token and logprob counts differ")
            for token_id, entry in zip(ids, entries):
                if entry.token != f"token_id:{token_id}" or not math.isfinite(entry.logprob):
                    raise ValueError("vLLM action token and logprob do not align")
                self.ids.append(token_id)
                self.logprobs.append(float(entry.logprob))

    def as_record(self):
        if not self.prompt_ids or not self.ids or not self.finish_reason:
            raise ValueError("vLLM stream omitted exact prompt IDs, action IDs, or termination")
        return {
            "prompt_ids": self.prompt_ids,
            "action_ids": self.ids,
            "old_logprobs": self.logprobs,
            "finish_reason": self.finish_reason,
        }


def install_openai_capture():
    import httpx
    from openai.resources.chat.completions import AsyncCompletions

    original = AsyncCompletions.create

    async def create(client, **kwargs):
        episode = active_episode.get()
        if episode is None or kwargs.get("stream") is not True:
            return await original(client, **kwargs)
        if kwargs.get("model") != episode.model:
            episode.errors.append("The LAMBDA route selected a different rollout model")
            raise RuntimeError(episode.errors[-1])
        if kwargs.get("tool_choice") == "required":
            kwargs["tool_choice"] = "auto"
        if episode.max_completion_tokens is not None:
            limits = [episode.max_completion_tokens]
            for limit_name in ("max_completion_tokens", "max_tokens"):
                requested = kwargs.pop(limit_name, None)
                if isinstance(requested, int) and requested > 0:
                    limits.append(requested)
            kwargs["max_completion_tokens"] = min(limits)
        kwargs.update(
            temperature=1.0, top_p=1.0, frequency_penalty=0.0, presence_penalty=0.0,
            logprobs=True, top_logprobs=0, n=1, seed=(episode.seed + episode.calls) % (2**63 - 1),
            timeout=httpx.Timeout(connect=30, read=900, write=60, pool=30),
        )
        kwargs["extra_body"] = {
            **(kwargs.get("extra_body") or {}),
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
            "repetition_penalty": 1.0,
            "top_k": -1,
            "min_p": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        phase = "policy_before"
        try:
            if episode.verify_policy:
                await episode.verify_policy()
            phase = "sampling_open"
            stream = await original(client, **kwargs)
        except BaseException as exc:
            episode.errors.append(f"{phase}: {type(exc).__name__}: {exc}")
            raise
        episode.calls += 1
        turn = Turn()

        async def observed_stream():
            phase = "sampling_stream"
            try:
                async with stream:
                    async for chunk in stream:
                        phase = "capture_tokens"
                        turn.observe(chunk)
                        phase = "sampling_stream"
                        yield chunk
                phase = "policy_after"
                if episode.verify_policy:
                    await episode.verify_policy()
                phase = "capture_finish"
                episode.turns.append(turn.as_record())
                episode.tool_calls += len(turn.tool_indices)
            except BaseException as exc:
                episode.errors.append(f"{phase}: {type(exc).__name__}: {exc}")
                raise

        return observed_stream()

    AsyncCompletions.create = create
