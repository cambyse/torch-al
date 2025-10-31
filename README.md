# torch-al

**Augmented Lagrangian optimizer for PyTorch** — a drop-in wrapper that enforces equality and
inequality constraints while letting you use any base optimizer (Adam, AdamW, SGD, ...).

## Install

```bash
pip install torch-al   # once released on PyPI
# or from source:
pip install -e .
```

## Quickstart

```python
import torch, torch.nn as nn
from torch_al import AugmentedLagrangian

model = nn.Linear(10, 1, bias=False)

def objective_and_constraints(x, y):
    pred = model(x).squeeze(-1)
    mse = ((pred - y) ** 2).mean()
    w = model.weight.view(-1)
    ceq = (w.norm() - 1.0).view(1)  # ||w||_2 = 1
    cineq = -w                      # w >= 0  ->  -w <= 0
    return mse, ceq, cineq

opt = AugmentedLagrangian(
    model.parameters(),
    base_optimizer_cls=torch.optim.AdamW,
    base_optimizer_kwargs=dict(lr=2e-3),
    rho=1.0, rho_scale=10.0, max_rho=1e5,
)

for step in range(200):
    x = torch.randn(64, 10)
    y = torch.randn(64)

    def closure():
        opt.zero_grad()
        f, ceq, cineq = objective_and_constraints(x, y)
        return {"objective": f, "eq": ceq, "ineq": cineq}

    loss = opt.step(closure)

    if (step + 1) % 50 == 0:
        with torch.no_grad():
            w = model.weight.view(-1)
            eq = (w.norm() - 1.0).abs().item()
            ineq = torch.relu(-w).norm().item()
        print(f"step={step+1} L_aug={loss.item():.4f}  ||eq||={eq:.2e}  ||ineq+||={ineq:.2e}")
```

## Design

- **Closure-driven**: Users provide a closure that returns the raw objective and constraint tensors.
- **Dual variables**: Maintains equality (`lambda_eq`) and inequality (`lambda_in >= 0`) multipliers.
- **Penalty schedule**: Optional auto-increase of `rho` when feasibility stalls.
- **Native optimizer API**: Supports param groups, `state_dict`/`load_state_dict`, and `add_param_group`.

## License

BSD-3-Clause
