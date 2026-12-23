"""Check the filter, smoother and EM terms against exact linear-Gaussian results."""

import math

import pytest
import torch

from diffkalman import DifferentiableKalmanFilter, DiffrentiableKalmanFilter, em_updates
from diffkalman.utils import SymmetricPositiveDefiniteMatrix

torch.set_default_dtype(torch.float64)

T, DX, DZ = 6, 2, 1
F = torch.tensor([[1.0, 0.1], [0.0, 0.9]])
H = torch.tensor([[1.0, 0.5]])
Q = torch.tensor([[0.3, 0.05], [0.05, 0.2]])
R = torch.tensor([[0.4]])
x0 = torch.tensor([0.5, -0.2])
P0 = torch.tensor([[1.0, 0.2], [0.2, 0.8]])


class Linear(torch.nn.Module):
    def __init__(self, A):
        super().__init__()
        self.register_buffer("A", A)

    def forward(self, x):
        return self.A @ x


@pytest.fixture
def model():
    torch.manual_seed(0)
    kf = DifferentiableKalmanFilter(DX, DZ, Linear(F), Linear(H), mc_samples=200_000)
    return kf, torch.randn(T, DZ)


def joint_gaussian():
    """Mean and covariance of (x_0, ..., x_T, z_1, ..., z_T), built directly."""
    # Every variable is a linear map of the independent noises (e0, w, v).
    n = DX + T * DX + T * DZ
    noise_cov = torch.block_diag(P0, *[Q] * T, *[R] * T)
    state_map = torch.zeros(DX, n)
    state_map[:, :DX] = torch.eye(DX)
    mean, maps, means_z, maps_z = [x0], [state_map], [], []
    for t in range(T):
        state_map = F @ state_map
        state_map[:, DX + t * DX : DX + (t + 1) * DX] += torch.eye(DX)
        mean.append(F @ mean[-1])
        maps.append(state_map)
        obs_map = H @ state_map
        start = DX + T * DX + t * DZ
        obs_map[:, start : start + DZ] += torch.eye(DZ)
        means_z.append(H @ mean[-1])
        maps_z.append(obs_map)
    A = torch.cat(maps + maps_z)
    return torch.cat(mean + means_z), A @ noise_cov @ A.T


def posterior(z):
    """Exact mean and covariance of all states given all observations."""
    mean, cov = joint_gaussian()
    n = (T + 1) * DX
    gain = cov[:n, n:] @ torch.linalg.inv(cov[n:, n:])
    return mean[:n] + gain @ (z.flatten() - mean[n:]), cov[:n, :n] - gain @ cov[n:, :n]


def noise():
    return Q.repeat(T, 1, 1), R.repeat(T, 1, 1)


def test_old_class_name_still_works():
    assert DiffrentiableKalmanFilter is DifferentiableKalmanFilter


def test_marginal_log_likelihood(model):
    kf, z = model
    mean, cov = joint_gaussian()
    n = (T + 1) * DX
    exact = torch.distributions.MultivariateNormal(mean[n:], cov[n:, n:]).log_prob(
        z.flatten()
    )
    Qs, Rs = noise()
    torch.testing.assert_close(kf.marginal_log_likelihood(z, x0, P0, Qs, Rs), exact)


def test_smoother_matches_exact_posterior(model):
    kf, z = model
    mean, cov = posterior(z)
    out = kf.sequence_smooth(z, x0, P0, *noise())
    torch.testing.assert_close(out["x0_smoothed"], mean[:DX])
    torch.testing.assert_close(out["P0_smoothed"], cov[:DX, :DX])
    for t in range(T):
        s, e = (t + 1) * DX, (t + 2) * DX
        torch.testing.assert_close(out["x_smoothed"][t], mean[s:e])
        torch.testing.assert_close(out["P_smoothed"][t], cov[s:e, s:e])
        # Covariance between consecutive states
        torch.testing.assert_close(
            out["smoothing_gain"][t] @ out["P_smoothed"][t], cov[s - DX : s, s:e]
        )


def test_samples_have_the_requested_covariance(model):
    kf, _ = model
    X = kf.draw_samples(400_000, x0, P0)
    torch.testing.assert_close(X.mean(0), x0, atol=0.01, rtol=0)
    torch.testing.assert_close(torch.cov(X.T), P0, atol=0.01, rtol=0)


def test_expected_joint_log_likelihood(model):
    kf, z = model
    mean, cov = posterior(z)

    def expected(A, b, S):
        """E[log N(Ax + b; 0, S)] for x from the posterior."""
        m = A @ mean + b
        second = A @ cov @ A.T + torch.outer(m, m)
        k = len(b)
        return -0.5 * (
            k * math.log(2 * math.pi)
            + torch.logdet(S)
            + torch.trace(torch.linalg.solve(S, second))
        )

    def select(t):
        M = torch.zeros(DX, (T + 1) * DX)
        M[:, t * DX : (t + 1) * DX] = torch.eye(DX)
        return M

    exact = expected(select(0), -x0, P0)
    for t in range(T):
        exact += expected(-H @ select(t + 1), z[t], R)
        exact += expected(select(t + 1) - F @ select(t), torch.zeros(DX), Q)

    Qs, Rs = noise()
    post = kf.sequence_smooth(z, x0, P0, Qs, Rs)
    estimate = kf.monte_carlo_expected_joint_log_likekihood(
        z, x0, P0,
        post["x0_smoothed"], post["P0_smoothed"],
        post["x_smoothed"], post["P_smoothed"],
        Qs, Rs,
        smoothing_gain=post["smoothing_gain"],
    )  # fmt: skip
    torch.testing.assert_close(estimate, exact, atol=0.05, rtol=0)


def test_em_improves_likelihood():
    torch.manual_seed(1)
    steps = 40
    x, zs = x0, []
    for _ in range(steps):
        x = F @ x + torch.linalg.cholesky(Q) @ torch.randn(DX)
        zs.append(H @ x + R.sqrt() @ torch.randn(DZ))
    kf = DifferentiableKalmanFilter(DX, DZ, Linear(F), Linear(H), mc_samples=200)
    Qm = SymmetricPositiveDefiniteMatrix(3 * torch.eye(DX))
    Rm = SymmetricPositiveDefiniteMatrix(3 * torch.eye(DZ))
    opt = torch.optim.Adam([*Qm.parameters(), *Rm.parameters()], lr=0.05)
    ll = em_updates(
        kf, torch.stack(zs), x0, P0, Qm, Rm, opt,
        num_epochs=10, num_cycles=5, verbose=False,
    )["likelihoods"]  # fmt: skip
    assert ll[-1, -1] > ll[0, 0]
