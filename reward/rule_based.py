"""Apply the delivered-PDF reward to complete GRPO rollout groups."""

from __future__ import annotations

import base64
import binascii
from collections.abc import Iterable, Mapping
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from reward.pdf_stats import RULE_PROTOCOL as PDF_STATS_PROTOCOL, missing_report, score_pdf


RULE_ID = "delivery-stats-uncapped-v2"
RULE_PROTOCOL = {
    "id": RULE_ID,
    "delivery_reward": 1.0,
    "missing_reward": 0.0,
    "bonus_scale": 0.5,
    "transformation": "log1p(count) / log1p(reference)",
    "features": {
        "words": {"weight": 0.30, "reference": 1800},
        "pages": {"weight": 0.15, "reference": 10},
        "figures": {"weight": 0.35, "reference": 8},
        "tables": {"weight": 0.20, "reference": 5},
    },
    "pdf_parser": PDF_STATS_PROTOCOL["pdf_parser"],
    "figure_method": PDF_STATS_PROTOCOL["figure_method"],
}
RULE_SHA256 = hashlib.sha256(json.dumps(RULE_PROTOCOL, sort_keys=True).encode()).hexdigest()


def rescore_metrics(metrics: Mapping) -> dict:
    """Recompute a report score from stored raw counts and its delivery flag."""
    delivered = metrics["pdf_available"]
    if type(delivered) is not bool:
        raise ValueError("A report needs a boolean delivery flag")
    reward = RULE_PROTOCOL["missing_reward"]
    if delivered:
        contributions = []
        for feature, settings in RULE_PROTOCOL["features"].items():
            count = metrics[feature]
            if type(count) is not int or count < 0:
                raise ValueError(f"Expected a nonnegative integer count for {feature}")
            contributions.append(settings["weight"] * math.log1p(count) / math.log1p(settings["reference"]))
        reward = RULE_PROTOCOL["delivery_reward"] + RULE_PROTOCOL["bonus_scale"] * sum(contributions)
    return {
        **metrics,
        "reward": reward,
        "reward_checkpoint": RULE_ID,
        "reward_mode": "rule_pdf_stats",
        "rule_sha256": RULE_SHA256,
    }


def _report_metrics(episode: Mapping) -> dict:
    if episode.get("status") != "completed":
        return missing_report("rollout_incomplete")
    if episode.get("natural_stop") is not True:
        return missing_report("no_natural_stop")
    encoded = episode.get("pdf_base64")
    if not encoded:
        return missing_report("no_delivered_pdf")
    try:
        pdf = base64.b64decode(encoded, validate=True)
    except (binascii.Error, TypeError, ValueError):
        return missing_report("invalid_pdf")
    with TemporaryDirectory(prefix="dsarena-rule-pdf-") as folder:
        path = Path(folder) / "report.pdf"
        path.write_bytes(pdf)
        return score_pdf(path)


def report_reward(episode: Mapping) -> dict:
    return rescore_metrics(_report_metrics(episode))


def score_episode(episode: Mapping) -> dict:
    """Score one raw rollout episode, retaining a numerical zero on failed delivery."""
    return report_reward(episode)


def score_episodes(episodes: Iterable[Mapping]) -> list[dict]:
    """Return one reward per supplied episode in the original group order."""
    return [score_episode(episode) for episode in episodes]
