"""
Ensemble Smoother with Multiple Data Assimilation (ES-MDA)
----------------------------------------------------------



References
----------

Emerick, A.A., Reynolds, A.C. History matching time-lapse seismic data using
the ensemble Kalman filter with multiple data assimilations.
Comput Geosci 16, 639–659 (2012). https://doi.org/10.1007/s10596-012-9275-5

Alexandre A. Emerick, Albert C. Reynolds.
Ensemble smoother with multiple data assimilation.
Computers & Geosciences, Volume 55, 2013, Pages 3-15, ISSN 0098-3004,
https://doi.org/10.1016/j.cageo.2012.03.011.

https://gitlab.com/antoinecollet5/pyesmda

"""

import numpy as np
import pytest

from iterative_ensemble_smoother.esmda import ESMDA


def test_ESMDA_snapshot():
    """The purpose of this test is to alert the developer if any changes
    change the behavior of ESMDA. If this is intended, changing the
    expected value is perfectly fine."""

    rng = np.random.default_rng(42)

    # Problem size
    num_outputs = 100
    num_inputs = 50
    num_ensemble = 10
    alpha = 2

    # Prior is N(0, 1)
    X_prior = rng.normal(size=(num_inputs, num_ensemble))
    A = rng.normal(size=(num_outputs, num_inputs))

    def forward(X):
        return A @ X

    # Measurement errors
    F = rng.normal(size=(num_outputs, num_outputs))
    covariance = F.T @ F + np.diag(np.logspace(-10, 10, num=num_outputs))

    # Observations
    observations = rng.normal(size=num_outputs, loc=1)
    X = np.copy(X_prior)

    esmda = ESMDA(covariance, observations, alpha=alpha, seed=42)
    for _ in range(esmda.num_assimilations()):
        Y = forward(X)
        esmda.prepare_assimilation(Y=Y, truncation=1.0)
        X = esmda.assimilate_batch(X=X)

    expected = np.array([-1.07090935, 0.93111682, -0.41614521, -0.58934856])
    assert np.allclose(np.diag(X)[:4], expected)


@pytest.mark.filterwarnings("error::scipy.linalg.LinAlgWarning")
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("diagonal", [True, False])
def test_ESMDA_mixed_observation_units(dtype, diagonal):
    """Changing pressure and rate units must preserve the parameter update."""
    # Only the last member has nonzero flow, as at water breakthrough.
    x = np.array([[-2.0, 0.0, -1.0, 3.0]])
    y = np.array([[1.0, 3.0, 2.0, 2.0], [0.0, 0.0, 0.0, 2.0]])
    d = np.array([2.5, 0.75])
    draws = np.array([[0.25, -1.0, 0.75, 0.5], [-0.5, 0.25, 1.0, -0.75]])

    # Cxy = [2/3, 2], Cyy = diag(2/3, 1). Solve K (Cyy + 2 R) = Cxy.
    if diagonal:
        lower = np.eye(2)
        gain = np.array([[0.25, 2 / 3]])
    else:
        lower = np.array([[1.0, 0.0], [0.5, 1.0]])
        gain = np.array([[1.0, 14.0]]) / 25
    errors = lower @ draws
    expected = x + gain @ (d[:, None] + np.sqrt(2.0) * errors - y)
    atol = 1e-5 if dtype == np.float32 else 1e-11

    # MPa to Pa and L/s to m³/s. Supply the errors before inflation.
    for scale in (np.ones(2), np.array([1e6, 1e-3])):
        factor = scale[:, None] * lower
        covariance = factor @ factor.T
        if diagonal:
            covariance = covariance.diagonal()
        smoother = ESMDA(
            covariance=covariance.astype(dtype),
            observations=(scale * d).astype(dtype),
            alpha=2,
        )
        smoother.prepare_assimilation(
            Y=(scale[:, None] * y).astype(dtype),
            observation_perturbations=(scale[:, None] * errors).astype(dtype),
            truncation=1.0,
        )
        actual = smoother.assimilate_batch(X=x.astype(dtype))
        assert actual.dtype == dtype
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def test_scaling_and_shifting_parameters():
    """
    Check that ESMDA is invariant under per-parameter standardization.
    Forward model is applied to the NON-standardized X in both cases.

      (1) assimilate X directly
      (2) standardize X, assimilate, inverse-transform
    """
    rng = np.random.default_rng(42)
    n_params, n_ens, n_obs = 10, 100, 3
    A = rng.normal(size=(n_obs, n_params))

    def forward(X_unscaled):
        return A @ X_unscaled

    # Pull X far from N(0,1) so standardization is non-trivial
    X = rng.normal(loc=50.0, scale=7.0, size=(n_params, n_ens))
    covariance = np.ones(n_obs)
    observations = np.array([1.0, 2.0, 3.0])

    # --- ESMDA on X ---
    esmda1 = ESMDA(covariance, observations, alpha=3, seed=0)
    X1 = X.copy()
    for _ in range(esmda1.num_assimilations()):
        esmda1.prepare_assimilation(Y=forward(X1))
        X1 = esmda1.assimilate_batch(X=X1)

    # --- standardize -> ESMDA -> inverse ---
    mu = np.mean(X, axis=1, keepdims=True)  # per row (parameter) means
    sigma = np.std(X, axis=1, keepdims=True)  # per row (parameter) sigmas
    X2_std = (X - mu) / sigma  # transform to standardized

    esmda2 = ESMDA(covariance, observations, alpha=3, seed=0)
    for _ in range(esmda2.num_assimilations()):
        X2_unscaled = X2_std * sigma + mu  # Inverse transform
        Y = forward(X2_unscaled)  # Apply forward model in original space
        esmda2.prepare_assimilation(Y=Y)
        X2_std = esmda2.assimilate_batch(X=X2_std)  # in standardized space

    X2 = X2_std * sigma + mu  # Inverse transform

    assert np.allclose(X1, X2), "Assimilating in standardized space should match"


@pytest.fixture
def setup_small():
    """Small problem for correctness tests."""
    rng = np.random.default_rng(42)

    num_outputs = 4
    num_inputs = 5
    num_ensemble = 3

    A = rng.normal(size=(num_outputs, num_inputs))

    def g(X):
        return A @ X

    X_prior = rng.normal(size=(num_inputs, num_ensemble))
    covariance = np.exp(rng.normal(size=num_outputs))
    observations = A @ np.linspace(0, 1, num=num_inputs) + rng.normal(
        size=num_outputs, scale=0.01
    )

    return X_prior, covariance, observations, g


class TestOverwriteFalseDoesNotMutate:
    def test_that_inputs_are_not_mutated_when_overwrite_is_false(self, setup_small):
        X_prior, covariance, observations, g = setup_small
        num_inputs, num_ensemble = X_prior.shape

        rng = np.random.default_rng(123)
        missing = rng.choice(
            [True, False], size=(num_inputs, num_ensemble), p=[0.1, 0.9]
        )

        smoother = ESMDA(
            covariance=covariance,
            observations=observations,
            alpha=1,
            seed=1,
        )

        X = np.copy(X_prior)
        for _ in range(smoother.num_assimilations()):
            Y = g(X)
            Y_before = Y.copy()
            X_before = X.copy()
            missing_before = missing.copy()

            smoother.prepare_assimilation(Y=Y, overwrite=False)
            X = smoother.assimilate_batch(X=X, missing=missing, overwrite=False)

            assert np.array_equal(Y, Y_before), "Y was mutated"
            assert np.array_equal(X_before, X_prior), "X was mutated"
            assert np.array_equal(missing, missing_before), "missing was mutated"

    def test_that_overwrite_true_and_false_give_same_result(self, setup_small):
        X_prior, covariance, observations, g = setup_small

        # Run with overwrite=False
        overwrite = False
        smoother = ESMDA(
            covariance=covariance,
            observations=observations,
            alpha=1,
            seed=1,
        )
        X_no_overwrite = np.copy(X_prior)
        for _ in range(smoother.num_assimilations()):
            Y = g(X_no_overwrite)
            smoother.prepare_assimilation(Y=Y, overwrite=overwrite)
            X_no_overwrite = smoother.assimilate_batch(
                X=X_no_overwrite, overwrite=overwrite
            )

        # Run with overwrite=True
        overwrite = True
        smoother = ESMDA(
            covariance=covariance,
            observations=observations,
            alpha=1,
            seed=1,
        )
        X_overwrite = np.copy(X_prior)
        for _ in range(smoother.num_assimilations()):
            Y = g(X_overwrite)
            smoother.prepare_assimilation(Y=Y, overwrite=overwrite)
            X_overwrite = smoother.assimilate_batch(X=X_overwrite, overwrite=overwrite)

        assert np.allclose(X_no_overwrite, X_overwrite)


@pytest.fixture
def setup_large():
    rng = np.random.default_rng(42)

    num_outputs = 10_000
    num_inputs = 1_000
    num_ensemble = 100

    X_prior = rng.normal(size=(num_inputs, num_ensemble))
    Y_prior = rng.normal(size=(num_outputs, num_ensemble))
    covariance = np.exp(rng.normal(size=num_outputs))
    observations = rng.normal(size=num_outputs, loc=1)

    return X_prior, Y_prior, covariance, observations


class TestOverwriteMemory:
    @pytest.mark.limit_memory("56 MB")
    def test_ESMDA_memory_usage_without_overwrite(self, setup_large):
        X_prior, Y_prior, covariance, observations = setup_large

        esmda = ESMDA(covariance, observations, alpha=1, seed=1)
        for _ in range(esmda.num_assimilations()):
            esmda.prepare_assimilation(Y=Y_prior, overwrite=False)
            esmda.assimilate_batch(X=X_prior, overwrite=False)

    @pytest.mark.limit_memory("48 MB")
    def test_ESMDA_memory_usage_with_overwrite(self, setup_large):
        X_prior, Y_prior, covariance, observations = setup_large

        esmda = ESMDA(covariance, observations, alpha=1, seed=1)
        for _ in range(esmda.num_assimilations()):
            esmda.prepare_assimilation(Y=Y_prior, overwrite=True)
            esmda.assimilate_batch(X=X_prior, overwrite=True)


class TestESMDARealizationsDying:
    @pytest.mark.parametrize("seed", list(range(9)))
    def test_that_subspaces_have_full_rank_as_realizations_die(self, seed):
        """Consider the case with twice as many realizations as parameters.

        We start with a matrix

            parameters = [ identity(10) | zeros(10, 10) ] of shape (10, 20).

        Then in each iteration one realizations dies, starting on the left.
        In the prior, the first 10 realizations span a 10-dimensional space, while
        the last 10 realizations span a 0-dimensional space.

        Here we test that once the 10 first realizations have died out, the
        10 realizations that start out as zero have been updated and span
        a 10 dimensional subspace.
        """

        rng = np.random.default_rng(seed)

        # Problem size
        ensemble_size = 20
        num_params = 10
        num_responses = 100

        # Create a linear mapping g
        A = rng.normal(size=(num_responses, num_params))

        def g(X):
            return A @ X

        # Inputs and outputs
        parameters = np.zeros(shape=(num_params, ensemble_size))
        np.fill_diagonal(parameters, 1.0)  # Identity

        x_true = np.arange(num_params)
        observations = A @ x_true + rng.normal(size=(num_responses))
        covariance = np.ones(num_responses)

        # Create smoother
        smoother = ESMDA(
            covariance=covariance,
            observations=observations,
            alpha=10,  # Number of iterations
            seed=rng,
        )

        # Initially, the first 10 realization span a 10 dimensional space
        assert np.linalg.matrix_rank(parameters[:, :10]) == 10

        # Initially, the last 10 realization span a 0 dimensional space
        assert np.linalg.matrix_rank(parameters[:, 10:]) == 0

        X_i = np.copy(parameters)
        ensemble_mask = np.ones(ensemble_size, dtype=bool)

        for iteration in range(smoother.num_assimilations()):
            ensemble_mask[:iteration] = False

            # Run model forward and assimilate on living realizations
            Y_i = g(X_i)
            smoother.prepare_assimilation(Y=Y_i[:, ensemble_mask], truncation=0.99)

            X_i[:, ensemble_mask] = smoother.assimilate_batch(X=X_i[:, ensemble_mask])

        # In the posterior, the first 10 realization should span a 10 dimensional space
        assert np.linalg.matrix_rank(X_i[:, :10]) == 10
        # In the posterior, the last 10 realization should span a 10 dimensional space
        assert np.linalg.matrix_rank(X_i[:, 10:]) == 10


class TestESMDA:
    @pytest.mark.parametrize("seed", list(range(10)))
    def test_that_diagonal_covariance_gives_same_answer_as_dense(self, seed):
        rng = np.random.default_rng(seed)

        num_outputs = rng.choice([5, 10, 15, 25])
        num_inputs = rng.choice([5, 10, 15, 25])
        num_ensemble = rng.choice([5, 10, 15, 25])
        alpha = rng.choice([1, 3, 5])

        # Prior is N(0, 1)
        X_prior = rng.normal(size=(num_inputs, num_ensemble))
        Y_prior = rng.normal(size=(num_outputs, num_ensemble))

        # Measurement errors
        covariance = np.exp(rng.normal(size=num_outputs))

        # Observations
        observations = rng.normal(size=num_outputs, loc=1)

        esmda = ESMDA(
            covariance,
            observations,
            alpha=alpha,
            seed=seed,
        )
        X_posterior1 = np.copy(X_prior)
        for _ in range(esmda.num_assimilations()):
            esmda.prepare_assimilation(Y=Y_prior)
            X_posterior1 = esmda.assimilate_batch(X=X_posterior1)

        esmda = ESMDA(
            np.diag(covariance),
            observations,
            alpha=alpha,
            seed=seed,
        )
        X_posterior2 = np.copy(X_prior)
        for _ in range(esmda.num_assimilations()):
            esmda.prepare_assimilation(Y=Y_prior)
            X_posterior2 = esmda.assimilate_batch(X=X_posterior2)

        assert np.allclose(X_posterior1, X_posterior2)

    @pytest.mark.parametrize(
        "num_ensemble",
        [10, 100, 1000],
    )
    def test_that_alpha_as_integer_and_array_returns_same_result(self, num_ensemble):
        seed = num_ensemble
        rng = np.random.default_rng(seed)

        num_outputs = 2
        num_inputs = 1

        def g(x):
            """Transform a single ensemble member."""
            return np.array([np.sin(x / 2), x]) + 5

        def G(X):
            """Transform all ensemble members."""
            return np.array([g(x_i) for x_i in X.T]).squeeze().T

        # Prior is N(0, 1)
        X_prior = rng.normal(size=(num_inputs, num_ensemble))

        # Measurement errors
        covariance = np.eye(num_outputs)

        # The true inputs and observations, a result of running with N(1, 1)
        X_true = rng.normal(size=(num_inputs,)) + 1
        observations = G(X_true)

        # Create ESMDA instance from an integer `alpha` and run it
        esmda_integer = ESMDA(covariance, observations, alpha=5, seed=seed)
        X_i_int = np.copy(X_prior)
        for _ in range(esmda_integer.num_assimilations()):
            esmda_integer.prepare_assimilation(Y=G(X_i_int))
            X_i_int = esmda_integer.assimilate_batch(X=X_i_int)

        # Create another ESMDA instance from a vector `alpha` and run it
        esmda_array = ESMDA(covariance, observations, alpha=np.ones(5), seed=seed)
        X_i_array = np.copy(X_prior)
        for _ in range(esmda_array.num_assimilations()):
            esmda_array.prepare_assimilation(Y=G(X_i_array))
            X_i_array = esmda_array.assimilate_batch(X=X_i_array)

        # Exactly the same result with equal seeds
        assert np.allclose(X_i_int, X_i_array)

    # Linear transformation a x + b
    @pytest.mark.parametrize("a", [-2, 1, 3, 9])
    @pytest.mark.parametrize("b", [-2, 0, 1])
    # Likelihood information
    @pytest.mark.parametrize("X_true", [-2, 5, 10, 15])
    @pytest.mark.parametrize("C_D", [1, 3, 9])
    # Prior information
    @pytest.mark.parametrize("mu", [-1, 0, 6, 12])
    @pytest.mark.parametrize("S", [1, 3, 9])
    def test_that_result_corresponds_with_theory_for_1D_gauss_linear_case(
        self, mu, S, X_true, C_D, a, b
    ):
        mu, S, X_true, C_D, a, b = (
            float(mu),
            float(S),
            float(X_true),
            float(C_D),
            float(a),
            float(b),
        )

        # Here we test on a Guass-linear case.
        # The section "2.3.3 Bayes’ theorem for Gaussian variables" in the book
        # Pattern Recognition and Machine Learning by Bishop (2006) states that if
        # p(x)   = N(x | mu, S)
        # p(y|x) = N(y | a * x + b, C_D)
        # then
        # p(x | y) has
        # covariance COV = inv(inv(S) + a * inv(C_D) * a)
        # mean      MEAN = COV (a * inv(C_D) * (y - b) + inv(S) * mu)
        def G(X):
            """Transform all ensemble members."""
            return a * X + b

        # Analytical solution given by Bishop
        def inv(x):
            # Matrix inversion for 1D matrix
            return 1 / x

        COV = inv(inv(S) + a * inv(C_D) * a)
        MEAN = COV * ((a * inv(C_D)) * (G(X_true) - b) + inv(S) * mu)

        num_ensemble = 1_000
        num_inputs = 1

        # Create a random number generator
        parameters = [mu, S, X_true, C_D, a, b]
        seed = int(abs(sum(p_i * 10**i for i, p_i in enumerate(parameters))))
        rng = np.random.default_rng(seed)

        # Prior is p(x) ~ N(mu, S)
        X_prior = rng.normal(size=(num_inputs, num_ensemble), loc=mu, scale=np.sqrt(S))

        # Create ESMDA instance
        esmda = ESMDA(np.atleast_2d([C_D]), G(np.atleast_1d(X_true)), alpha=1, seed=rng)
        X_i = X_prior
        for _ in range(esmda.num_assimilations()):
            esmda.prepare_assimilation(Y=G(X_i))
            X_i = esmda.assimilate_batch(X=X_i)

        # Check that analytical solution is close to ESMDA posterior
        # np.isclose(a, b) := abs(`a` - `b`) <= (`atol` + `rtol` * abs(`b`))
        assert np.isclose(X_i.mean(), MEAN, rtol=0.1, atol=0.2)
        assert np.isclose(X_i.var(ddof=1), COV, rtol=0.1, atol=0.1)

    @pytest.mark.parametrize("seed", list(range(100)))
    def test_that_result_corresponds_with_theory_for_gauss_linear_case(self, seed):
        # Here we test on a Guass-linear case.
        # The section "2.3.3 Bayes’ theorem for Gaussian variables" in the book
        # Pattern Recognition and Machine Learning by Bishop (2006) states that if
        # p(x)   = N(x | mu, C_M)
        # p(y|x) = N(y | A x + b, C_D)
        # then
        # p(x | y) has
        # covariance COV = inv(inv(C_M) + A^T @ inv(C_D) @ A)
        # mean      MEAN = COV (A^T * inv(C_D) * (y - b) + inv(C_M) * mu)
        #                = mu + C_M A^T (A C_M A^T + C_D)^-1 A (x - mu)

        # Generate data
        rng = np.random.default_rng(seed)
        num_ensemble = 10_000
        num_inputs, num_outputs = 5, 4

        # Inputs
        mu = rng.normal(size=num_inputs)
        C_M_factor = rng.normal(size=(num_inputs, num_inputs))
        C_M = C_M_factor.T @ C_M_factor + np.eye(num_inputs)

        # Transformation
        A = rng.normal(size=(num_outputs, num_inputs))
        b = rng.normal(size=num_outputs)

        def G(x):
            if x.ndim == 1:
                return A @ x + b
            return (b.reshape(-1, 1) + (A @ x)).squeeze()

        assert np.allclose(
            G(np.arange(num_inputs)), G(np.arange(num_inputs).reshape(-1, 1)).squeeze()
        )

        # Output covariance
        C_D_factor = rng.normal(size=(num_outputs, num_outputs))
        C_D = C_D_factor.T @ C_D_factor + np.eye(num_outputs)

        # Analytical solution given by Bishop
        X_true = mu + 10
        inv = np.linalg.inv
        COV = inv(inv(C_M) + A.T @ inv(C_D) @ A)
        MEAN = COV @ ((A.T @ inv(C_D)) @ (G(X_true) - b) + inv(C_M) @ mu)
        MEAN2 = mu + C_M @ A.T @ inv(A @ C_M @ A.T + C_D) @ A @ (X_true - mu)
        assert np.allclose(MEAN, MEAN2)  # Both ways to compute mean is equivalent

        # Prior is p(x) ~ N(mu, C_M)
        X_prior = rng.multivariate_normal(mean=mu, cov=C_M, size=num_ensemble).T
        assert G(X_prior).shape == (num_outputs, num_ensemble)

        # Create ESMDA instance
        esmda = ESMDA(C_D, G(X_true), alpha=1, seed=rng)
        X_i = np.copy(X_prior)
        for _ in range(esmda.num_assimilations()):
            esmda.prepare_assimilation(Y=G(X_i))
            X_i = esmda.assimilate_batch(X=X_i)

        # Check that analytical solution is close to ESMDA posterior
        relative_error_mean = np.linalg.norm(X_i.mean(axis=1) - MEAN) / np.linalg.norm(
            MEAN
        )
        print("relative_error_mean", relative_error_mean)

        assert relative_error_mean < 0.05

        # TODO: The errors in the covariance matrix estimation is always pretty high
        # why is this?
        covariance = (
            (X_i - np.mean(X_i, axis=1, keepdims=True)) @ X_i.T / (X_i.shape[1] - 1)
        )

        relative_error_covariance = np.linalg.norm(covariance - COV) / np.linalg.norm(
            COV
        )
        print("relative_error_covariance", relative_error_covariance)

        assert relative_error_covariance < 1.2

    # Likelihood information
    @pytest.mark.parametrize("X_true", [5, 10])
    @pytest.mark.parametrize("C_D", [1, 3])
    # Prior information
    @pytest.mark.parametrize("mu", [0, 2, 4])
    @pytest.mark.parametrize("S", [1, 3, 9])
    # Number of iterations
    @pytest.mark.parametrize("alpha", [5, 10, 15])
    def test_that_single_and_multiple_assimil_give_same_res_for_1D_gauss_linear_case(
        self, alpha, mu, S, X_true, C_D
    ):
        mu, S, X_true, C_D = float(mu), float(S), float(X_true), float(C_D)
        # Here we test on a Guass-linear case.
        # The section "2.3.3 Bayes' theorem for Gaussian variables" in the book
        # Pattern Recognition and Machine Learning by Bishop (2006) states that if
        # p(x)   = N(x | mu, S)
        # p(y|x) = N(y | a * x + b, C_D)
        # then
        # p(x | y) has
        # covariance COV = inv(inv(S) + a * inv(C_D) * a)
        # mean      MEAN = COV (a * inv(C_D) * (y - b) + inv(S) * mu)

        def G(X):
            """Transform all ensemble members."""
            a, b = 1, 1
            return a * X + b

        num_ensemble = 10_000
        num_inputs = 1

        # Create a random number generator
        parameters = [alpha, mu, S, X_true, C_D]
        seed = int(abs(sum(p_i * 10**i for i, p_i in enumerate(parameters))))
        rng = np.random.default_rng(seed)

        # Prior is p(x) ~ N(mu, S)
        X_prior = rng.normal(size=(num_inputs, num_ensemble), loc=mu, scale=np.sqrt(S))

        # Create ESMDA instance with single iteration
        esmda = ESMDA(np.diag([C_D]), G(np.atleast_1d(X_true)), alpha=1, seed=rng)
        X_i_single = np.copy(X_prior)
        for _ in range(esmda.num_assimilations()):
            esmda.prepare_assimilation(Y=G(X_i_single))
            X_i_single = esmda.assimilate_batch(X=X_i_single)

        # Create ESMDA instance with multiple iterations
        esmda = ESMDA(np.diag([C_D]), G(np.atleast_1d(X_true)), alpha=alpha, seed=rng)
        X_i_multiple = np.copy(X_prior)
        for _ in range(esmda.num_assimilations()):
            esmda.prepare_assimilation(Y=G(X_i_multiple))
            X_i_multiple = esmda.assimilate_batch(X=X_i_multiple)

        # Check that summary statistics of solutions are close to each other
        # np.isclose(a, b) := abs(`a` - `b`) <= (`atol` + `rtol` * abs(`b`))
        assert np.isclose(X_i_single.mean(), X_i_multiple.mean(), rtol=0.05)
        assert np.isclose(X_i_single.var(), X_i_multiple.var(), rtol=0.1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("diagonal", [True, False])
def test_that_float_dtypes_are_preserved(dtype, diagonal):
    """If every matrix passed is of a certain dtype, then the output
    should also be of the same dtype. 'linalg' does not support float16
    nor float128."""

    rng = np.random.default_rng(42)

    num_outputs = 20
    num_inputs = 10
    num_ensemble = 25

    # Prior is N(0, 1)
    X_prior = rng.normal(size=(num_inputs, num_ensemble))
    Y_prior = rng.normal(size=(num_outputs, num_ensemble))

    # Measurement errors
    covariance = np.exp(rng.normal(size=num_outputs))
    if not diagonal:
        covariance = np.diag(covariance)

    # Observations
    observations = rng.normal(size=num_outputs, loc=1)

    # Convert types
    X_prior = X_prior.astype(dtype)
    Y_prior = Y_prior.astype(dtype)
    covariance = covariance.astype(dtype)
    observations = observations.astype(dtype)

    # Create ESMDA instance from an integer `alpha` and run it
    esmda = ESMDA(covariance, observations, alpha=1, seed=1)

    for _ in range(esmda.num_assimilations()):
        esmda.prepare_assimilation(Y=Y_prior)
        X_posterior = esmda.assimilate_batch(X=X_prior)

    # Check that dtype of returned array matches input dtype
    assert X_posterior.dtype == dtype


def test_row_by_row_assimilation():
    # Create problem instance
    rng = np.random.default_rng(42)

    num_outputs = 4
    num_inputs = 5
    num_ensemble = 3

    A = rng.normal(size=(num_outputs, num_inputs))

    def g(X):
        return A @ X

    # Prior is N(0, 1)
    X_prior = rng.normal(size=(num_inputs, num_ensemble))

    covariance = np.exp(rng.normal(size=num_outputs))
    observations = A @ np.linspace(0, 1, num=num_inputs) + rng.normal(
        size=num_outputs, scale=0.01
    )

    # =========== Using one large batch ===========
    smoother = ESMDA(
        covariance=covariance,
        observations=observations,
        alpha=2,
        seed=1,
    )
    X = np.copy(X_prior)
    for iteration in range(smoother.num_assimilations()):
        smoother.prepare_assimilation(Y=g(X))
        X = smoother.assimilate_batch(X=X)

    X_posterior_one_batch = np.copy(X)

    # =========== Using many small batches ===========
    smoother = ESMDA(
        covariance=covariance,
        observations=observations,
        alpha=2,
        seed=1,
    )
    X = np.copy(X_prior)

    for iteration in range(smoother.num_assimilations()):
        smoother.prepare_assimilation(Y=g(X))
        for idx in range(X.shape[0]):
            X[[idx], :] = smoother.assimilate_batch(X=X[[idx], :])

    X_posterior_many_batches = np.copy(X)

    assert np.allclose(X_posterior_one_batch, X_posterior_many_batches)


def test_row_by_row_assimilation_order():
    """A regression test for issue #232.

    The problem was that in a SVD call we had

        sp.linalg.svd(a, overwrite_a=True, ...)

    but the array a was used later on in the function. This bug was not spotted
    because when the input array is contiguous (C-order), then no actual overwrite
    is done by the SVD. However, in F-order it does overwrite the input array,
    which does lead to the wrong values being used later on in the function.

    The fix is to carefully review all usage of 'overwrite_a' and only keep
    overwriting if the input array is not used later on, and is not part
    of the input arguments to a function.
    """
    rng = np.random.default_rng(42)

    num_outputs = 4
    num_inputs = 5
    num_ensemble = 3

    A = rng.normal(size=(num_outputs, num_inputs))

    def g(X):
        return A @ X

    X_prior = rng.normal(size=(num_inputs, num_ensemble))
    covariance = np.exp(rng.normal(size=num_outputs))
    observations = A @ np.linspace(0, 1, num=num_inputs) + rng.normal(
        size=num_outputs, scale=0.01
    )

    # We need two instances because each call to 'compute_transition_matrix'
    # increments the random number generator.
    smoother1 = ESMDA(
        covariance=covariance,
        observations=observations,
        alpha=2,
        seed=1,
    )

    smoother2 = ESMDA(
        covariance=covariance,
        observations=observations,
        alpha=2,
        seed=1,
    )

    X1 = np.copy(X_prior)
    X2 = np.copy(X_prior)

    for iteration in range(smoother1.num_assimilations()):
        smoother1.prepare_assimilation(Y=np.ascontiguousarray(g(X1)))
        X1 = smoother1.assimilate_batch(X=X1)

        smoother2.prepare_assimilation(Y=np.asfortranarray(g(X2)))
        X2 = smoother2.assimilate_batch(X=X2)

    assert np.allclose(X1, X2)


def test_that_observations_and_responses_must_have_matching_float_dtypes():
    """Observations, covariance, and responses must share the same float dtype.
    Parameters (X) can have any float dtype and the result preserves X's dtype."""
    rng = np.random.default_rng(42)

    num_outputs = 4
    num_inputs = 5
    num_ensemble = 3

    A = rng.normal(size=(num_outputs, num_inputs))

    def g(X):
        return A @ X

    X_prior = rng.normal(size=(num_inputs, num_ensemble))
    covariance = np.exp(rng.normal(size=num_outputs))
    observations = A @ np.linspace(0, 1, num=num_inputs) + rng.normal(
        size=num_outputs, scale=0.01
    )

    # Test that mismatched dtypes between observations and covariance are rejected
    with pytest.raises(ValueError, match="dtype mismatch"):
        ESMDA(
            covariance=covariance.astype(np.float32),
            observations=observations.astype(np.float64),
        )

    # Test that integer dtypes are not allowed
    with pytest.raises(TypeError, match="floating dtype"):
        ESMDA(
            covariance=np.arange(num_outputs) + 1,  # <- Integer
            observations=observations,
        )

    # Test that matching float32 observations and covariance are accepted
    smoother_f32 = ESMDA(
        covariance=covariance.astype(np.float32),
        observations=observations.astype(np.float32),
        seed=1,
    )

    # Test that Y must match observations dtype
    with pytest.raises(ValueError, match="dtype"):
        smoother_f32.prepare_assimilation(Y=g(X_prior).astype(np.float64))

    # Test that matching Y dtype works
    smoother = ESMDA(
        covariance=covariance,
        observations=observations,
        seed=1,
    )
    smoother.prepare_assimilation(Y=g(X_prior))

    # Test that float32 X is allowed and result preserves X dtype
    X_f32 = X_prior.astype(np.float32)
    result = smoother.assimilate_batch(X=X_f32)
    assert result.dtype == np.float32


def test_prepare_assimilation_scales_observation_perturbations_by_alpha():
    """When observation perturbations are provided, prepare_assimilation must scale
    it by sqrt(alpha), matching the internal perturb_observations path.

    Uses a two-step scenario (alpha=[2.0, 2.0]) so that alpha != 1 in each step.
    The unscaled observation perturbations are recovered from the first smoother's
    stored D_obs and provided to a second smoother; both should produce identical
    results.
    """
    rng = np.random.default_rng(7)

    num_outputs = 4
    num_inputs = 5
    num_ensemble = 6

    A = rng.normal(size=(num_outputs, num_inputs))

    def g(X):
        return A @ X

    X_prior = rng.normal(size=(num_inputs, num_ensemble))
    covariance = np.exp(rng.normal(size=num_outputs))
    observations = rng.normal(size=num_outputs, loc=1)
    alpha = np.array([2.0, 2.0])

    def run_smoother(seed, observation_perturbations_per_step=None):
        smoother = ESMDA(
            covariance=covariance,
            observations=observations,
            alpha=alpha,
            seed=seed,
        )
        X = np.copy(X_prior)
        d_obs_list = []
        for step in range(smoother.num_assimilations()):
            Y = g(X)
            kwargs = {}
            if observation_perturbations_per_step is not None:
                kwargs["observation_perturbations"] = (
                    observation_perturbations_per_step[step]
                )
            smoother.prepare_assimilation(Y=Y, **kwargs)
            d_obs_list.append(smoother.D_obs_minus_D + Y)
            X = smoother.assimilate_batch(X=X)
        return X, d_obs_list

    # First run: generate D_obs internally.
    X1, d_obs_list = run_smoother(seed=1)

    # Recover unscaled observation perturbations from the stored D_obs values.
    # D_obs = observations + sqrt(alpha_val) * observation_perturbations
    # => observation_perturbations = (D_obs - observations) / sqrt(alpha_val)
    alpha_val = alpha[0]  # both steps have the same alpha after normalization
    observation_perturbations_per_step = [
        (d_obs - observations[:, np.newaxis]) / (alpha_val**0.5) for d_obs in d_obs_list
    ]

    # Second run: provide externally computed unscaled observation perturbations.
    # Use a different seed so this also verifies the provided values are used.
    X2, _ = run_smoother(
        seed=999,
        observation_perturbations_per_step=observation_perturbations_per_step,
    )

    assert np.allclose(X1, X2)


def test_zero_covariance_raises():
    """A zero element in a 1D covariance causes division by zero in invert_subspace."""
    covariance = np.array([1.0, 0.0, 1.0])
    observations = np.array([1.0, 2.0, 3.0])
    with pytest.raises(
        ValueError,
        match=(
            "All elements of `covariance` must be strictly positive "
            "when it is a 1D array."
        ),
    ):
        ESMDA(covariance, observations)


if __name__ == "__main__":
    import pytest

    pytest.main(
        args=[
            __file__,
            "-v",
            "-k TestOverwriteMemory",
            "-x",
        ]
    )
