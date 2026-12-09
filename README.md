# Linear paintability and improper correspondence coloring for graphs with excluded clique minors

Qian Peng and Peiwei Wu. Preprint, December 10, 2026. Version 2.0.0. The first edition is archived separately. [First-edition DOI](https://doi.org/10.5281/zenodo.25017031)

[Read the manuscript](linear_paintability_hadwiger.pdf) | [LaTeX source](main.tex) | [Citation metadata](CITATION.cff)

For every finite simple graph $G$, let $h(G)$ be the largest order of a clique minor. Theorem 1.1 gives the following bounds uniformly over all graph orders.

| Parameter | Uniform bound | Exact large-order coefficient | Recursive and final plane orders |
| --- | ---: | ---: | :---: |
| Chromatic number | $99.417\,h(G)$ | $258483/2600$ | 3, 3 |
| List chromatic number | $114.047\,h(G)$ | $6226957231/54600000$ | 3, 3 |
| Paint number | $154.150\,h(G)$ | $38845797071/252000000$ | 4, 4 |

The exact coefficients multiply $H=h(G)+1$ with an additive constant in the large-order proof. A separate density argument covers $\log H\le890$. The ordinary bound falls below $100h(G)$, and the online coefficient falls below the $200$ in Postle and Wood's ordinary coloring theorem. The proofs use published pre-2026 theorem inputs. [Postle and Wood](https://arxiv.org/abs/2612.07294)

## Results

- On at most $H^{6/5}$ vertices, a graph excluding $K_H$ has list chromatic number at most $18.01H$ and paint number at most $32.37H$ for $\log H\ge870$. A fractional obstruction identifies a dense subgraph in a separator-tree leaf. An exposure supermartingale bounds the cost of assigning overlapping samples to distinct clique models.
- For arbitrary order, a lexicographic odometer grows several unrooted models and charges their live histories once. Integral flow assigns each contested vertex to one carrier. Projective-plane incidences prescribe how the resulting pieces meet at the recursive and final steps.
- Among graphs excluding $K_{t+1}$, the extremal paint number has order $t$, while the extremal Alon-Tarsi number has order $t\sqrt{\log t}$. Every nonempty graph satisfies $\operatorname{AT}(G)\ge1+\lceil\operatorname{mad}(G)/2\rceil$.
- For list coloring, painting, and proper correspondence coloring at value $z\ge4k$, an induced $k$-connected subgraph retains at least $z-2k-\lceil k/2\rceil+1$. For lists and painting, Theorem 1.4(b) gives the reserved-prefix bound at $3P/2\le k\le8P$, $\log P\ge740$, $h(G)<P$, and $z\ge18k+1$.
- On graphs excluding $K_{t+1}$, every $t$-fold correspondence cover permits bounded defect, and $t$ is sharp. If induced $k$-connected pieces have bounded order and $k\ge3$, then $3k-4$ labels suffice for bounded clustering. Theorem 1.5 specializes this to excluded complete bipartite minors and gives $45t+74$ labels for graphs excluding $K_{t+1}$ when $t\ge2$.

## Authors

- Qian Peng, corresponding author. [Email](mailto:qianpeng@student.unimelb.edu.au) | [ORCID 0009-0009-2486-2485](https://orcid.org/0009-0009-2486-2485)
- Peiwei Wu. [ORCID 0009-0008-3096-1669](https://orcid.org/0009-0008-3096-1669)

## Verification

The [standalone verifier](scripts/verify_linear_paintability_hadwiger.py) uses the Python 3.8+ standard library. It checks rational enclosures, schedules, all 84 combinations of coloring mode and plane orders, and finite graph, game, path, flow, and correspondence-cover examples. The manuscript proves the general graph statements. The [summary](verification_summary.json) records the exact coefficients and the number of checks by subject.

```sh
OMP_NUM_THREADS=1 PYTHONHASHSEED=17 python3 -W error scripts/verify_linear_paintability_hadwiger.py
shasum -a 256 -c SHA256SUMS.txt
```

To write the summary elsewhere, pass `--json PATH`.

## Typesetting

Run `tectonic -X compile main.tex` to build `main.pdf`. The release copy is named `linear_paintability_hadwiger.pdf`. The original source filename `linear_paintability_hadwiger.tex` also compiles from this checkout and reads `main.tex`. The figures and bibliography are included in the main source.

The work is licensed under [Creative Commons Attribution 4.0 International](LICENSE).
