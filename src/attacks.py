"""Untargeted L-infinity evasion attacks: FGSM, PGD and MI-FGSM.

Adapted from my MNIST adversarial-attack homework (ai-hw-fall-2026-aa) and moved to ImageNet
resolution. Inputs are pixels in [0, 1]; every attack returns x_adv with
||x_adv - x||_inf <= eps and x_adv in [0, 1]. Each step *increases* the cross-entropy loss of
the true label.

  FGSM     Goodfellow et al. 2015, https://arxiv.org/abs/1412.6572
  PGD      Madry et al. 2018,      https://arxiv.org/abs/1706.06083
  MI-FGSM  Dong et al. 2018,       https://arxiv.org/abs/1710.06081  (better black-box transfer)
"""
import torch
import torch.nn.functional as F


def _loss_grad(model, x, y):
    x = x.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    (grad,) = torch.autograd.grad(loss, x)
    return grad


def _project(x_adv, x, eps):
    return torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0.0, 1.0)


def fgsm(model, x, y, eps):
    return (x + eps * _loss_grad(model, x, y).sign()).clamp(0.0, 1.0).detach()


def pgd(model, x, y, eps, steps=10, alpha=None, early_stop=False):
    """PGD with a uniform random start inside the eps-ball; step size 2.5*eps/steps.

    early_stop=True (white-box evaluation only): an image is frozen as soon as an iterate fools
    the model, i.e. it counts as broken if ANY of the iterates is adversarial, and the batch
    stops once every image is fooled. This is never weaker than keeping the last iterate and
    saves most of the compute at larger eps. Not used for transfer attacks, where pushing
    past the source model's boundary is what makes examples transfer."""
    alpha = alpha if alpha is not None else 2.5 * eps / steps
    x_adv = _project(x + torch.empty_like(x).uniform_(-eps, eps), x, eps)
    for _ in range(steps):
        xg = x_adv.detach().clone().requires_grad_(True)
        logits = model(xg)
        (grad,) = torch.autograd.grad(F.cross_entropy(logits, y), xg)
        step = alpha * grad.sign()
        if early_stop:
            active = (logits.argmax(1) == y).view(-1, 1, 1, 1)
            if not active.any():
                break
            step = step * active
        x_adv = _project(x_adv + step, x, eps).detach()
    return x_adv


def mifgsm(model, x, y, eps, steps=10, mu=1.0):
    """Momentum iterative FGSM: L1-normalised gradients accumulated with decay mu."""
    alpha = eps / steps
    x_adv, g = x.clone(), torch.zeros_like(x)
    for _ in range(steps):
        grad = _loss_grad(model, x_adv, y)
        grad = grad / grad.abs().flatten(1).mean(1).clamp_min(1e-12).view(-1, 1, 1, 1)
        g = mu * g + grad
        x_adv = _project(x_adv + alpha * g.sign(), x, eps).detach()
    return x_adv


ATTACKS = {"FGSM": fgsm, "PGD": pgd, "MI-FGSM": mifgsm}


def run_attack(name, model, x, y, eps, bs=32, seed=0, **kw):
    """Attack a whole set in batches. x, y on CPU; returns x_adv on CPU."""
    dev = next(model.parameters()).device
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs].to(dev), y[i:i + bs].to(dev)
        out.append(xb.cpu() if eps == 0 else ATTACKS[name](model, xb, yb, eps, **kw).cpu())
    return torch.cat(out)
