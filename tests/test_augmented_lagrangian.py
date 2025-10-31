import torch
import torch.nn as nn
from torch_al import AugmentedLagrangian

def test_construct_and_step():
    torch.manual_seed(0)
    model = nn.Linear(4, 1, bias=False)

    def objective_and_constraints():
        x = torch.randn(8, 4)
        pred = model(x).squeeze(-1)
        mse = (pred ** 2).mean()
        w = model.weight.view(-1)
        ceq = (w.norm() - 1.0).view(1)
        cineq = -w
        return mse, ceq, cineq

    opt = AugmentedLagrangian(model.parameters(), base_optimizer_kwargs=dict(lr=1e-2))

    def closure():
        opt.zero_grad()
        f, ceq, cineq = objective_and_constraints()
        return {"objective": f, "eq": ceq, "ineq": cineq}

    loss = opt.step(closure)
    assert torch.is_tensor(loss)
    sd = opt.state_dict()
    opt.load_state_dict(sd)