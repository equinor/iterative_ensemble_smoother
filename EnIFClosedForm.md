Let $\mathbf{C}$ be the lower-triangular coefficient matrix of the affine map in
[Example 2, Eq. (10)](https://arxiv.org/pdf/2501.09016v2#page=5), with the variable
ordering of $\mathbf{C}(\pi^\ast)$ in [Eq. (61)](https://arxiv.org/pdf/2501.09016v2#page=22).
Let $\mathbf{U}$ be the ensemble matrix used for the fit, with one member per
row and centred columns in this variable order.

For a fixed row $j$, let $c_d = c_{j,j} > 0$ be the diagonal coefficient and
$\mathbf{c}_{\mathrm{off}}$ collect the allowed off-diagonal coefficients. Write
$\mathbf{c} = [\mathbf{c}_{\mathrm{off}}^\top, c_d]^\top$ for the coefficients to
fit. Take $\mathbf{X}$ from the columns of $\mathbf{U}$ corresponding to
$\mathbf{c}_{\mathrm{off}}$, in the same order, and let $\mathbf{v}$ be column
$j$ of $\mathbf{U}$. This gives the reduced data matrix
$\mathbf{U}_{\mathrm{reduced}} = [\mathbf{X}\;\mathbf{v}]$, with the column for
the diagonal coefficient last.

The vector $\mathbf{U}_{\mathrm{reduced}}\mathbf{c}$ contains the values of $S_j$
on the ensemble, and $\partial S_j / \partial \nu_j = c_d$. Replace the
expectation in Eq. (9) by the average over the $n$ ensemble members and multiply
by $n$. Adding an $L_2$ penalty on the off-diagonal coefficients gives the row
objective

$$
f(\mathbf{c}) = \frac{1}{2}\lVert \mathbf{U}_{\mathrm{reduced}}\mathbf{c}\rVert_2^2
- n\log(c_d) + \frac{\lambda}{2}\lVert \mathbf{c}_{\mathrm{off}}\rVert_2^2,
$$

where $\lambda > 0$ is the penalty weight for this summed objective.

Split the product into its off-diagonal and diagonal parts, and set
$\boldsymbol{\beta} = -\mathbf{c}_{\mathrm{off}}/c_d$ to factor out $c_d$:

$$
\mathbf{U}_{\mathrm{reduced}}\mathbf{c}
= \mathbf{X}\mathbf{c}_{\mathrm{off}} + \mathbf{v} c_d
= c_d(\mathbf{v} - \mathbf{X}\boldsymbol{\beta}).
$$

The objective becomes

$$
f(\boldsymbol{\beta},c_d) = \frac{c_d^2}{2}\left(
\lVert \mathbf{v} - \mathbf{X}\boldsymbol{\beta}\rVert_2^2
+ \lambda\lVert \boldsymbol{\beta}\rVert_2^2 \right) - n\log(c_d).
$$

For a fixed $c_d$, the log term is constant in $\boldsymbol{\beta}$ and the
positive factor $c_d^2/2$ only rescales the expression in parentheses. Its
minimiser is therefore the same for every $c_d > 0$. It is the ridge regression
solution $\tilde{\boldsymbol{\beta}}$ given by the normal equations

$$
(\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})\tilde{\boldsymbol{\beta}}
= \mathbf{X}^\top\mathbf{v}.
$$

Let $\alpha$ be the value of the expression in parentheses at this solution:

$$
\alpha = \lVert \mathbf{v} - \mathbf{X}\tilde{\boldsymbol{\beta}}\rVert_2^2
+ \lambda\lVert \tilde{\boldsymbol{\beta}}\rVert_2^2.
$$

Substituting $\tilde{\boldsymbol{\beta}}$ leaves an objective in $c_d$ alone:

$$
f(\tilde{\boldsymbol{\beta}},c_d) = \frac{1}{2}\alpha c_d^2 - n\log(c_d).
$$

For $\alpha > 0$, the minimum is where the derivative with respect to $c_d$ is
zero: $\alpha c_d - n/c_d = 0$. Taking the positive root and recovering the
off-diagonal coefficients gives

$$
\hat{c}_d = \sqrt{\frac{n}{\alpha}}, \qquad
\widehat{\mathbf{c}}_{\mathrm{off}} = -\hat{c}_d\tilde{\boldsymbol{\beta}}.
$$
