# The FMM-JEPA attention operator

Consider one head and one image. Let $S$ be its nonempty set of visible patches, with original grid coordinates $p_i$. Patch $i$ has query $q_i$, key $k_i$, and value $v_i$. The confirmation model uses head dimension $d=64$, $R=64$ learned features per head and local radius $r=1$.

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

The encoder builds $M$ and $z$ once per head and reuses them for each query. Positivity gives a nonzero denominator for each visible query. On the visible patches, the global affinity matrix factors as $\Phi_q\Phi_k^\top$, so its rank is at most $R$. Dividing each row by its positive sum preserves that rank. The global branch includes the local neighbors as well as distant patches. The rank bound applies to the global branch alone.

This rearrangement is the normalized linear-attention identity in Katharopoulos et al. (ICML 2020, §3.2). Here the query and key feature maps use separate sets of learned directions, and each summary covers the whole visible image. [Transformers are RNNs](https://proceedings.mlr.press/v119/katharopoulos20a.html)

## Local branch

The neighborhood $\mathcal N(i)$ contains visible patches $j$ at original-grid distance $\lVert p_i-p_j\rVert_\infty\leq r$. It includes the query itself and up to eight visible neighbors at radius one. Masking keeps gaps in the grid. The local branch uses raw query and key magnitudes with $\tau=\sqrt d$ in the confirmation model.

```math
s_{ij}=q_i^\top k_j/\tau,\qquad
a_{ij}=
\begin{cases}
\displaystyle\frac{\exp(s_{ij})}{\sum_{m\in\mathcal N(i)}\exp(s_{im})}, & j\in\mathcal N(i),\\
0, & j\notin\mathcal N(i).
\end{cases}
\qquad
\ell_i=\sum_{j\in\mathcal N(i)}a_{ij}v_j.
```

The tiled CUDA implementation streams through the neighbors. It tracks the maximum score $m_i$, the shifted sum $Z_i=\sum_{j\in\mathcal N(i)}\exp(s_{ij}-m_i)$, and the corresponding weighted sum of values. When the running maximum increases, it rescales both sums. Backward reconstructs a neighbor’s probability as $\exp(s_{ij}-m_i)/Z_i$ from two separately saved FP32 scalars. For example, when two scores equal $2^{24}$, the stored maximum and shifted sum are $2^{24}$ and $2$, giving weights of exactly $1/2$. Saving their combined log-normalizer in FP32 would lose the $\log 2$ term at this magnitude.

With upstream gradient $u_i=\partial\mathcal L/\partial\ell_i$, the gradient of a neighbor’s score is $a_{ij}u_i^\top(v_j-\ell_i)$. The public CPU and tiled CUDA backward paths subtract the output vector from each value **before** the dot product. For example, take two equally weighted values $(2^{26},0)$ and $(2^{26},2)$ and upstream gradient $(1,1)$. Their mean is $(2^{26},1)$ and the two score gradients are $-1/2$ and $+1/2$. Computing two large dot products separately and subtracting them in FP32 can give zero for both gradients.

The original study reduction returned zero key gradients in this example. The default public training path now uses the centered derivative. To select the study reduction explicitly, call `learned_kernel_attention(..., archived_backward=True)`. Inference follows the original forward computation in both cases. The released Food101 metrics are observed readouts. Whether training encountered this numerical regime is unknown.

To reproduce both numerical examples on CPU, run `FMM_TILED_DEVICE=cpu jupyter execute --timeout=150 notebooks/05_tiled_local_attention.ipynb` from the repository root. It tests the public FP32 implementation against the closed forms. The shared-value test also calls `reference.dense_learned_kernel_reference` with FP64 projections, learned directions and scalar parameters as an independent check.

For a given key or value, the backward pass gathers contributions from all queries whose neighborhoods include it. The grid adjacency is symmetric, while the learned attention weights can differ in the two directions.

## Per-head mixture

A learned logit $b$ sets the local weight $\gamma=\sigma(b)$. Each valid query returns a convex mixture, with independently normalized global and local contributions. Padded queries return zero.

```math
y_i=(1-\gamma)g_i+\gamma\ell_i.
```

Nguyen et al. already learned weights for local and global attention in FMMformer (§3.3, Eq. 12). Their formulation has two learned positive weights. Here one scalar per head sets both weights, which sum to one, and the local window follows the two-dimensional patch coordinates even after masking. [FMMformer paper](https://proceedings.neurips.cc/paper/2021/file/f621585df244e9596dc70a39b579efb1-Paper.pdf#page=6)

For $n$ token slots (including batch padding) and $L=(2r+1)^2$ possible neighbors, the two feature projections and global summary contractions take $O(nRd)$ work per head. The local reductions take $O(nLd)$. With these dimensions fixed, the mixing work is linear in $n$. Building the neighborhood lookup also requires a table over the full original image grid, including masked positions. The JEPA predictor retains dense attention.

The global factorization and local streaming softmax evaluate the stated mixture exactly in real arithmetic. Numerical tests compare finite-precision implementations against a dense reference and closed-form examples. The corrected kernel passed all 88 checks on an A100. [Numerical test results](../results/tiled_attention_equivalence.json) · [Whole-step speed study](SPEED.md)

[Reference operator](../recovered_source/experiments/19_compute_and_gate/operator.ipynb) · [Tiled kernel and numerical tests](../notebooks/05_tiled_local_attention.ipynb) · [Study protocol](STUDY.md)
