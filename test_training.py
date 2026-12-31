"""Run python -B -m unittest -v test_training for offline checks without any model files."""

import copy
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from reward.evidence import page_windows
from reward.pdf_stats import figure_stats
from reward.rule_based import rescore_metrics
from train_sdft import build_example, validate_episode
from train_sft import local_stats, normalize
from trainer.shared_prefix import plan_prefix_segments
from training import Example, TrainingObjective, dummy_example, token_kl


class TinyCausalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 8)
        self.lm_head = nn.Linear(8, 32, bias=False)

    def model(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=self.embed(input_ids).cumsum(1))


def segment():
    def turn(ids, tokens):
        return dict(
            prompt_ids=ids, action_ids=tokens, old_logprobs=[-1.0] * len(tokens)
        )

    return list(
        plan_prefix_segments(
            [turn([1, 2, 3], [4, 5]), turn([1, 2, 3, 4, 5, 6, 7], [8, 9])], merge=True
        )
    )[0]


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)

    def test_masked_ce_and_all_student_gradients(self):
        seg = segment()
        student = TinyCausalModel()
        student.requires_grad_(False)
        objective = TrainingObjective(student, chunk=2)
        reference = copy.deepcopy(student)
        ex = Example(
            torch.tensor(seg.input_ids),
            torch.tensor(seg.action_positions),
            torch.tensor(seg.action_ids),
            torch.rand(4),
        )
        self.assertEqual(ex.loc.tolist(), [2, 3, 6, 7])
        dense = reference.lm_head(reference.model(ex.ids[None]).last_hidden_state)[
            0, :-1
        ]
        weights = torch.zeros(len(dense))
        weights[ex.loc] = ex.weights
        expected = (
            F.cross_entropy(dense, ex.ids[1:], reduction="none") * weights
        ).sum()
        expected.backward()
        result = objective(ex)
        result.backward()
        torch.testing.assert_close(result, expected)
        for p, q in zip(student.parameters(), reference.parameters(), strict=True):
            self.assertIsNotNone(p.grad)
            torch.testing.assert_close(p.grad, q.grad)

    def test_global_mixture_and_dummy(self):
        rows = []
        for i in range(4):
            x = dummy_example(False)
            x.weights.fill_(1.0)
            rows.append((x, int(i == 3)))
        normalize(rows, local_stats(rows), dict(labels=4), "ce")
        self.assertAlmostEqual(
            sum(x.weights.item() for x, src in rows if not src), 0.95
        )
        self.assertAlmostEqual(rows[3][0].weights.item(), 0.05)
        model = TrainingObjective(TinyCausalModel())
        model(dummy_example(False)).backward()
        for p in model.parameters():
            self.assertEqual(p.grad.abs().max().item(), 0)

    def test_exact_full_vocab_kl_both_directions(self):
        for direction in ("forward", "reverse"):
            q = torch.randn(4, 32, requires_grad=True)
            p = torch.randn(4, 32, requires_grad=True)
            kl = token_kl(q, p, direction, 1.5)
            a, b = (p.detach(), q) if direction == "forward" else (q, p.detach())
            expected = (
                torch.distributions.kl_divergence(
                    torch.distributions.Categorical(logits=a / 1.5),
                    torch.distributions.Categorical(logits=b / 1.5),
                )
                * 1.5**2
            )
            torch.testing.assert_close(kl, expected)
            kl.sum().backward()
            self.assertIsNone(p.grad)
            self.assertGreater(q.grad.norm().item(), 0.0)

    def test_teacher_suffix_ema_and_overflow(self):
        seg = segment()
        ex = build_example(seg, [13, 14, 15], 2, 12, 32)
        torch.testing.assert_close(ex.teacher_ids[ex.teacher_loc + 1], ex.labels)
        torch.testing.assert_close(ex.ids[ex.loc + 1], ex.labels)
        self.assertEqual(ex.teacher_ids[5:].tolist(), ex.ids[2:].tolist())
        with self.assertRaises(ValueError):
            build_example(seg, [13, 14, 15], 2, 11, 32)
        with self.assertRaises(ValueError):
            build_example(seg, [13], 5, 12, 32)
        with self.assertRaises(ValueError):
            build_example(seg, [13], 2, 12, 32, vision_ids={13})
        student = TinyCausalModel()
        teacher = copy.deepcopy(student)
        net = TrainingObjective(student, teacher, chunk=1)
        loss = net(ex)
        loss.backward()
        self.assertGreater(loss.item(), 0.0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        before = teacher.lm_head.weight.detach().clone()
        torch.optim.SGD(student.parameters(), lr=0.1).step()
        net.update_teacher(0.9)
        torch.testing.assert_close(
            teacher.lm_head.weight, 0.9 * before + 0.1 * student.lm_head.weight
        )

    def test_reject_stale_or_incomplete_rollout(self):
        episode = dict(policy_version="new", repeat=0, trainable=True, turns=[{}])
        reply = dict(policy_version="new", episodes=[episode])
        self.assertEqual(validate_episode(reply, "new", 0), episode["turns"])
        for change in [
            dict(policy_version="old"),
            dict(repeat=2),
            dict(capture_errors=["error"]),
        ]:
            with self.assertRaises(ValueError):
                validate_episode(
                    dict(reply, episodes=[dict(episode, **change)]), "new", 0
                )
        with self.assertRaises(ValueError):
            validate_episode(reply, "old", 0)

    def test_grpo_delivery_subplots_and_whole_report(self):
        self.assertEqual(rescore_metrics({"pdf_available": False})["reward"], 0.0)
        counts = dict(pdf_available=True, words=1800, figures=8, tables=5, pages=10)
        self.assertAlmostEqual(rescore_metrics(counts)["reward"], 1.5)
        for key in ("words", "figures", "tables", "pages"):
            self.assertGreater(
                rescore_metrics({**counts, key: 2 * counts[key]})["reward"], 1.5
            )
        self.assertEqual(
            figure_stats("Figure 1: (a) (b) (c)\nFigure 2: pairplot")["figures"], 4
        )
        pages = list(map(str, range(25)))
        self.assertEqual(page_windows(pages, 1), [list(enumerate(pages, 1))])


if __name__ == "__main__":
    unittest.main()
