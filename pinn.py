import torch
import torch.nn as nn
import torch.autograd as autograd
import matplotlib.pyplot as plt

# Simple network
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1, 20), nn.Tanh(),
            nn.Linear(20, 20), nn.Tanh(),
            nn.Linear(20, 1)
        )

    def forward(self, x):
        return self.layers(x)

# PDE: u''(x) = -pi^2 * sin(pi*x), with u(0)=u(1)=0
def physics_loss(model, x):
    x.requires_grad = True
    u = model(x)
    grads = autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    grads2 = autograd.grad(grads, x, torch.ones_like(grads), create_graph=True)[0]
    residual = grads2 + (torch.pi**2) * torch.sin(torch.pi * x)
    return torch.mean(residual**2)

def boundary_loss(model):
    bc1 = model(torch.tensor([[0.0]], dtype=torch.float32))
    bc2 = model(torch.tensor([[1.0]], dtype=torch.float32))
    return (bc1**2 + bc2**2).mean()

# Training
model = PINN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for step in range(500): # reduzimos o treino a menos passos para ampliar taxa de erro já que estamos com um modelo 1D
    # Random points in domain with small noise
    x = torch.rand(50, 1, dtype=torch.float32)
    x_noisy = x + 0.6 * torch.rand_like(x) # adicionado ruido (levemente) para simular medição real

    # Compute physics and boundary losses
    loss = 0.5 * physics_loss(model, x_noisy) + 0.2 * boundary_loss(model) #menor prioridade à physics loss, mais realista

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 200 == 0:
        print(f"Step {step}, Loss: {loss.item():.6f}")

# Visualize
x_test = torch.linspace(0, 1, 100, dtype=torch.float32).view(-1, 1)
u_pred = model(x_test).detach().numpy()
u_true = torch.sin(torch.pi * x_test).numpy()

plt.plot(x_test, u_pred, label="PINN")
plt.plot(x_test, u_true, label="Analytical Solution")
plt.fill_between(
    x_test.flatten(),
    u_pred.flatten(),
    u_true.flatten(),
    color='orange', alpha=0.3, label="Error"
)
plt.legend()
plt.xlabel("x")
plt.ylabel("u(x)")
plt.title("PINN vs Analytical Solution")
plt.show()
