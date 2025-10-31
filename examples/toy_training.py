import torch
import torch.nn as nn
from torch_al import AugmentedLagrangian

# Toy model: enforce ||w||_2 = 1 and w >= 0
model = nn.Linear(10, 1, bias=False)

def objective_and_constraints(x, y):
    pred = model(x).squeeze(-1)
    mse = ((pred - y) ** 2).mean()
    w = model.weight.view(-1)
    ceq = (w.norm() - 1.0).view(1)  # equality
    cineq = -w                      # inequality
    return mse, ceq, cineq

opt = AugmentedLagrangian(
    model.parameters(),
    base_optimizer_cls=torch.optim.Adam,
    base_optimizer_kwargs=dict(lr=1e-2),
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
        print(f"step={step+1}  L_aug={loss.item():.4f}  ||eq||={eq:.2e}  ||ineq+||={ineq:.2e}")
