# Linear paintability and improper correspondence coloring for graphs with excluded clique minors

Qian Peng and Peiwei Wu. Preprint, December 10, 2026. Version 1.0.0.

[Read the paper](linear_paintability_hadwiger.pdf) · [LaTeX source](linear_paintability_hadwiger.tex) · [Citation metadata](CITATION.cff)

The paint number of every finite simple graph is at most $394.825$ times its Hadwiger number. For graphs excluding $K_H$ with at most $H^{6/5}$ vertices, the bound is $38.177H$ when $\ln H\ge 140$. The proof controls an adaptive painting game by recording permanent stage graduations, then joins disjoint clique models using linked subgraphs.

On graphs excluding $K_{t+1}$, the extremal paint number has order $t$ and the extremal Alon–Tarsi number has order $t\sqrt{\ln t}$. For every $t$-fold correspondence cover there is a transversal with defect bounded in terms of $t$, and the palette is sharp. For $t\ge2$, a $(45t+74)$-fold cover suffices for bounded clustering. A separate connectivity theorem applies to both paintability and proper correspondence coloring.

## Authors

- Qian Peng, corresponding author. [Email](mailto:qianpeng@student.unimelb.edu.au) · [ORCID 0009-0009-2486-2485](https://orcid.org/0009-0009-2486-2485)
- Peiwei Wu. [ORCID 0009-0008-3096-1669](https://orcid.org/0009-0008-3096-1669)

## Numerical and finite checks

The standalone verifier requires Python 3.8 or later and uses the standard library. It checks rational inequalities and enclosures, separation-tree capacities, and finite game, path, and cover examples. The paper gives analytic proofs for arbitrary graphs. The [recorded summary](verification_summary.json) is deterministic.

```sh
OMP_NUM_THREADS=1 PYTHONHASHSEED=17 python3 -W error scripts/verify_linear_paintability_hadwiger.py --json verification_summary.json
shasum -a 256 -c SHA256SUMS.txt
```

## Typesetting

The LaTeX file includes both TikZ figures and its bibliography. To build in a directory of your choice, run `tectonic --outdir DIRECTORY linear_paintability_hadwiger.tex` with an existing output directory.

The work is licensed under [Creative Commons Attribution 4.0 International](LICENSE).

