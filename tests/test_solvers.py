import numpy as np
import pytest

from welsch_solver import (
    default_hinge_B,
    gnc_cauchy_light,
    gnc_welsch,
    gnc_welsch_hinge,
    gnc_welsch_light,
    gnc_welsch_light_hinge,
    sample_cilwe,
    trimmed_ls,
)

N, ETA, TAU, P = 256, 2, 39, 0.3
M = int(3 * N / (1 - P))          # three times the counting bound m*


@pytest.fixture(scope="module")
def instance():
    return sample_cilwe(M, P, n=N, eta=ETA, tau=TAU, rng=1)


def test_instance_follows_the_model(instance):
    C, z, s = instance
    assert C.shape == (M, N) and z.shape == (M,) and s.shape == (N,)
    assert np.all(np.count_nonzero(C, axis=1) == TAU)
    assert set(np.unique(C)) == {-1.0, 0.0, 1.0}
    assert np.abs(s).max() <= ETA
    assert np.abs(z).max() <= TAU
    concealed = np.mean(z != C @ s)
    assert abs(concealed - P) < 0.06


SOLVERS = {
    "gnc_welsch_light": lambda C, z: gnc_welsch_light.solve(C, z, ETA),
    "gnc_welsch_light_hinge": lambda C, z: gnc_welsch_light_hinge.solve(C, z, ETA, TAU, filterthresh=TAU),
    "gnc_welsch": lambda C, z: gnc_welsch.solve(C, z, ETA),
    "gnc_welsch_hinge": lambda C, z: gnc_welsch_hinge.solve(C, z, ETA, TAU, filterthresh=TAU),
    "gnc_cauchy_light": lambda C, z: gnc_cauchy_light.solve(C, z, ETA),
    "trimmed_ls": lambda C, z: trimmed_ls.solve(C, z, P, eta=ETA),
}


@pytest.mark.parametrize("name", list(SOLVERS))
def test_exact_recovery(instance, name):
    C, z, s = instance
    s_hat, n_iterations = SOLVERS[name](C, z)
    assert s_hat.dtype == np.int64 and s_hat.shape == (N,)
    assert n_iterations > 0
    assert np.array_equal(s_hat, s)


def test_oracle_stop_only_shortens_the_run(instance):
    C, z, s = instance
    blind, n_blind = gnc_welsch_light.solve(C, z, ETA)
    oracle, n_oracle = gnc_welsch_light.solve(C, z, ETA, s_true=s)
    assert np.array_equal(blind, oracle)
    assert n_oracle <= n_blind


def test_default_hinge_bound():
    assert default_hinge_B(2, 39, filterthresh=17) == pytest.approx(17 + 3 * np.sqrt(78))


def test_trimmed_ls_without_clipping(instance):
    C, z, s = instance
    s_hat, _ = trimmed_ls.solve(C, z, P)
    assert np.array_equal(s_hat, s)
