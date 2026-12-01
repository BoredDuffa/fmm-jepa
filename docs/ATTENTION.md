# The FMM-JEPA attention operator

Consider one head and one image. Let $S$ be the set of visible patches, with original grid coordinates $p_i$. Patch $i$ has query $q_i$, key $k_i$, and value $v_i$. The confirmation model uses head dimension $d=64$, feature rank $R=64$, and local radius $r=1$.

## Global branch

For each feature index $a$, learn separate directions $w^q_a$ and $w^k_a$. Write $\widehat{x}=x/\max(\lVert x\rVert_2,10^{-6})$. The query feature map is a softmax over the learned directions, with the key map defined analogously using $w^k$.

```math
\phi_q(q_i)_a =
\frac{\exp\!\left(\beta\sqrt d\,\widehat q_i^\top\widehat w^q_a\right)}
{\sum_{b=1}^{R}\exp\!\left(\beta\sqrt d\,\widehat q_i^\top\widehat w^q_b\right)}.
```

Here $\beta$ is a learned per-head scale constrained between $0.25$ and $4$. Both feature maps have positive entries that sum to one. The global affinity $\phi_q(q_i)^\top\phi_k(k_j)$ defines a row-normalized weighted average over all visible keys.

```math
g_i =
\frac{\sum_{j\in S}\bigl(\phi_q(q_i)^\top\phi_k(k_j)\bigr)v_j}
     {\sum_{j\in S}\phi_q(q_i)^\top\phi_k(k_j)}
=
\frac{M^\top\phi_q(q_i)}{z^\top\phi_q(q_i)},
\qquad
M=\sum_{j\in S}\phi_k(k_j)v_j^\top,\quad z=\sum_{j\in S}\phi_k(k_j).
```

The encoder builds $M$ and $z$ once per head and reuses them for each query. This computes the stated learned kernel without materializing a dense patch-by-patch attention matrix.

## Local branch

The neighborhood $\mathcal N(i)$ contains visible patches $j$ at original-grid distance $\lVert p_i-p_j\rVert_\infty\leq r$. It includes the query itself and up to eight visible neighbors at radius one. Masking keeps gaps in the grid. The local branch uses raw query and key magnitudes with $\tau=\sqrt d$ in the confirmation model.

```math
s_{ij}=q_i^\top k_j/\tau,\quad
a_{ij}=\frac{\exp(s_{ij})}{\sum_{m\in\mathcal N(i)}\exp(s_{im})},\quad
\ell_i=\sum_{j\in\mathcal N(i)}a_{ij}v_j.
```

The tiled CUDA implementation accumulates the same numerator and normalizer in a streaming softmax. When the running maximum increases, it rescales the accumulated sums before adding the next neighbor. The backward pass reconstructs $a_{ij}$ using the saved log-normalizer. With upstream gradient $u_i=\partial\mathcal L/\partial\ell_i$, the score gradient is $a_{ij}u_i^\top(v_j-\ell_i)$. This allows the kernel to gather gradients over the symmetric neighborhood without saving an expanded key/value tensor.

## Per-head mixture

A learned logit $b$ sets the local weight $\gamma=\sigma(b)$. Each valid query returns a convex mixture, with independently normalized global and local contributions. Padded queries return zero.

```math
y_i=(1-\gamma)g_i+\gamma\ell_i.
```

For fixed head width, rank, and radius, this mixing computation scales linearly with the number of patches. The global term directly evaluates its learned kernel in real arithmetic. The JEPA predictor retains dense attention.

[Reference operator](../recovered_source/experiments/19_compute_and_gate/operator.ipynb) · [Tiled kernel and numerical tests](../notebooks/05_tiled_local_attention.ipynb) · [Study protocol](STUDY.md)
