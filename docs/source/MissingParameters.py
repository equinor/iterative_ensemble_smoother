# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.15.2
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Partly active grid cells in LocalizedESMDA
#
# Suppose a zone has a fixed top and an uncertain base. Each column below
# is a realization at the same location. Layers count down from the top
# in 2 m increments. A cell below the base has no porosity parameter.
# Assigning it zero porosity would change the covariance with the data.
#
# This example keeps geometry fixed during one update. It assumes that
# a row represents comparable rock wherever it exists. Check that
# assumption before matching rows across different grid geometries.

# %%
import matplotlib.pyplot as plt
import numpy as np

from iterative_ensemble_smoother import LocalizedESMDA

rng = np.random.default_rng(347)
thickness_m = np.repeat([4, 6, 8, 10, 12], [12, 10, 8, 1, 1])
layer = np.arange(1, 8)[:, None]
active = 2 * layer <= thickness_m
level = rng.normal(0.24, 0.02, thickness_m.size)
prior = np.where(
    active, level - 0.01 * layer + rng.normal(0, 0.005, active.shape), np.nan
)

# %% [markdown]
# ## Select rows before preparing the update
#
# Each row needs at least two active members for a sample covariance.
# Here we require ten as an illustrative sampling policy. Keep excluded
# rows in the original model so their active values retain the prior.
# The mask has the same shape as X and True means missing.

# %%
support = active.sum(axis=1)
keep = support >= 10
missing = ~active[keep]
# Use finite placeholders. Multiplying NaN by zero still yields NaN.
X = np.where(missing, 0.0, prior[keep])
assert np.isfinite(X).all()
print("Active members per layer:", support)

# %% [markdown]
# The mask applies only to parameters. Suppose we observe porosity in
# layers 1 and 4. Layer 4 has no response in some realizations. For this
# example drop its observation for everyone, preserving the ensemble
# columns. Filter the measurement and its error variance in the same order.
# For a full observation covariance, subset both axes.

# %%
responses = prior[[0, 3]]
observations = np.array([0.25, 0.22])
variances = np.array([0.01**2, 0.01**2])
complete = np.isfinite(responses).all(axis=1)
if not complete.any():
    raise ValueError("No observation has a complete response ensemble")

# %% [markdown]
# ## Update and restore the original grid
#
# With identity localization, each parameter uses its active members for
# the cross-covariance with the response. The response covariance still
# uses the full ensemble. The smoother returns a rectangular array.
# Discard updates at absent cells before using the result in a model.

# %%
smoother = LocalizedESMDA(
    observations=observations[complete],
    covariance=variances[complete],
    alpha=1,
    seed=42,
)
smoother.prepare_assimilation(Y=responses[complete])
updated = smoother.assimilate_batch(X=X, missing=missing)
posterior = prior.copy()
posterior[keep] = np.where(missing, np.nan, updated)

np.testing.assert_array_equal(np.isfinite(posterior), active)
np.testing.assert_array_equal(posterior[~keep], prior[~keep])
assert not np.array_equal(prior[keep][~missing], updated[~missing])

# %%
fig, axes = plt.subplots(2, 1, figsize=(8, 4), layout="constrained")
for ax, values, title in zip(axes, [prior, posterior], ["Prior", "After one update"]):
    ax.set_facecolor("lightgrey")
    image = ax.imshow(values, aspect="auto", vmin=0.10, vmax=0.32)
    ax.set_yticks(np.arange(len(support)), labels=layer[:, 0])
    ax.set_ylabel("Layer")
    ax.set_title(title)
axes[-1].set_xlabel("Realization index")
fig.colorbar(image, ax=axes, label="Porosity (fraction)")
plt.show()

# %% [markdown]
# Grey cells stay absent. Layers 5 and 6 retain the few active prior
# values they had. Layer 7 is absent everywhere.
#
# An alternative is to extend the field onto a common grid before
# assimilation and map it back afterwards. Extrapolation makes an
# assumption about the field outside the zone and changes the statistics.
# The [discussion of issue 347](https://github.com/equinor/iterative_ensemble_smoother/issues/347)
# reports better results with ERTBOX extrapolation in the author's tests.
# This example illustrates mask handling only. It does not compare recovery
# accuracy or determine an optimal support threshold.
