# diffkalman

A differentiable (extended) Kalman filter in PyTorch. Write the dynamics and measurement models as `nn.Module`s, linear or not, and fit their parameters and the noise covariances from measurements alone.

- Filtering and Rauch–Tung–Striebel smoothing
- Jacobians computed by `torch.func`, so no hand derivation
- Monte Carlo expectation-maximization (EM) for learning model and noise parameters
- Tested against the exact linear-Gaussian solution

## Installation

Requires Python 3.11 or newer.

```bash
pip install "diffkalman[cpu] @ git+https://github.com/NISCHALPI/diff-kalman.git"
```

## Quick start

A constant-velocity target whose position is measured with noise. The filter starts with wrong noise covariances and learns better ones.

```python
import torch
from diffkalman import DifferentiableKalmanFilter, em_updates
from diffkalman.utils import SymmetricPositiveDefiniteMatrix

torch.manual_seed(0)


class ConstantVelocity(torch.nn.Module):
    def forward(self, x):
        return torch.stack([x[0] + 0.1 * x[1], x[1]])


class Position(torch.nn.Module):
    def forward(self, x):
        return x[:1]


f, h = ConstantVelocity(), Position()

# Simulate 100 measurements
x, measurements = torch.tensor([0.0, 1.0]), []
for _ in range(100):
    x = f(x) + 0.05 * torch.randn(2)
    measurements.append(h(x) + 0.5 * torch.randn(1))
z = torch.stack(measurements)  # (T, dim_z)

kf = DifferentiableKalmanFilter(dim_x=2, dim_z=1, f=f, h=h)
x0, P0 = torch.zeros(2), torch.eye(2)

# Trainable covariances, initialised with a guess
Q = SymmetricPositiveDefiniteMatrix(0.1 * torch.eye(2))
R = SymmetricPositiveDefiniteMatrix(torch.eye(1))

history = em_updates(
    kf, z, x0, P0, Q, R,
    optimizer=torch.optim.Adam([*Q.parameters(), *R.parameters()], lr=0.01),
    num_epochs=20,
    num_cycles=5,
    verbose=False,
)
print("log likelihood:", history["likelihoods"][0, 0].item(), "->", history["likelihoods"][-1, -1].item())

with torch.no_grad():
    out = kf.sequence_smooth(
        z, x0, P0,
        Q=Q().repeat(len(z), 1, 1),  # (T, dim_x, dim_x)
        R=R().repeat(len(z), 1, 1),  # (T, dim_z, dim_z)
    )
print(out["x_post"].shape, out["x_smoothed"].shape)  # filtered, smoothed
```

To learn the models as well, give `f` or `h` trainable parameters and pass them to the optimizer.

## API

`DifferentiableKalmanFilter(dim_x, dim_z, f, h, mc_samples=100)`

| Method | Purpose |
|---|---|
| `predict`, `update`, `predict_update` | One step at a time |
| `sequence_filter` | Filter a whole sequence |
| `sequence_smooth` | Filter, then smooth |
| `marginal_log_likelihood` | log p(z₁, …, z_T) |
| `monte_carlo_expected_joint_log_likekihood` | EM objective |

Noise modules in `diffkalman.utils`: `SymmetricPositiveDefiniteMatrix` and `DiagonalSymmetricPositiveDefiniteMatrix`. Each takes an initial matrix.

Models with extra inputs (such as a control or a time step) receive them through `f_args` and `h_args`, tuples of tensors whose first dimension is time.

For non-linear models the filter linearizes around the current estimate, so results are approximate.

## Development

```bash
pip install -e ".[cpu]" pytest
pytest
```

## License

MIT. See [LICENSE](LICENSE).
