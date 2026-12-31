"""PriFT target weights and dense-vs-masked gradient checks. Run python prift.py."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def weights(logits, y):
    # Official PriFT implementation. Exclude ties other than the actual target.
    probs = logits.float().softmax(-1)
    target = probs.gather(1, y[:, None])
    lower = torch.where(probs < target, probs, 0.0).sum(-1)
    return torch.stack((target[:, 0], (lower + target[:, 0] >= 0.5).float()), -1)


def positions(spans, length):
    out = torch.cat([torch.arange(a, b) for a, b in spans])
    assert out.min() > 0 and out.max() < length and torch.all(out[1:] > out[:-1])
    return out - 1, out


def ce(hidden, head, y, w):
    return (F.cross_entropy(head(hidden).float(), y, reduction="none") * w).sum()


def test():
    torch.manual_seed(14)
    x = torch.randn(2, 8, 7)
    head = torch.nn.Linear(7, 11, bias=False)
    y = torch.randint(0, 11, (2, 8))
    ref = torch.randn(2, 8, 11)
    ref[0, 1] = 0
    masks = [[(2, 4), (6, 8)], [(1, 4), (5, 7)]]
    for variant in (0, 1):
        h = x.clone().requires_grad_()
        head.zero_grad()
        w_all = []
        labs = []
        loss = 0
        for i in range(2):
            loc, target = positions(masks[i], 8)
            tok = y[i, target]
            w = weights(ref[i, loc], tok)[:, variant]
            loss += ce(h[i, loc], head, tok, w)
            label = torch.full((8,), -100)
            label[target] = tok
            labs.append(label)
            w_all.append(w)
            for j in range(len(tok)):
                prob = ref[i, loc[j]].softmax(-1)
                v = prob[tok[j]]
                exp = v if variant == 0 else ((prob[prob < v].sum() + v) >= 0.5).float()
                torch.testing.assert_close(w[j], exp)
        denom = sum(len(w) for w in w_all)
        (loss / denom).backward()
        g = h.grad.clone()
        hg = head.weight.grad.clone()
        other = x.clone().requires_grad_()
        head.zero_grad()
        labels = torch.stack(labs)[:, 1:].reshape(-1)
        full = F.cross_entropy(
            head(other[:, :-1]).reshape(-1, 11),
            labels,
            reduction="none",
            ignore_index=-100,
        )
        dense = (full[labels != -100] * torch.cat(w_all)).sum() / denom
        dense.backward()
        torch.testing.assert_close(g, other.grad)
        torch.testing.assert_close(hg, head.weight.grad)
        torch.testing.assert_close(loss / denom, dense)
        print("loss and gradient verification OK", variant)


if __name__ == "__main__":
    test()
