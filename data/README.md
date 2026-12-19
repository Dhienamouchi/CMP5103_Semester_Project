# Dataset

`puzzles.json` holds `{id, numbers, target}` per puzzle: the only information future methods may receive.
`dataset_manifest.json` records the generation protocol and results.

## Protocol (`configs/dataset.yaml`, version 2.0.0)

1. Seed `random.Random(seed)`; domain `[number_min, number_max]`, `allow_repeats: true` (repeats allowed; every occurrence must be used once).
2. Draw four integers uniformly and independently (with replacement; without if `allow_repeats: false`), then sort them (canonical form).
3. Skip canonical duplicates (recorded). Solve exactly (`Fraction`); skip unsolvable candidates (recorded).
4. Assign each unique solvable candidate to a **difficulty band** by its solution count. Keep it if its band's quota is not yet full, otherwise exclude it (recorded as `excluded_band_full`). Selection is first-fit in draw order; ids `puzzle_0001...` follow selection order.
5. Stop when every quota is met or `max_candidates` draws are used; fail loudly if a quota is unmet.

Because draws are uniform over ordered tuples, multisets with repeated values are less likely than all-distinct ones.

**Difficulty metric (`distinct_solution_count`):** the number of distinct expression strings that use each input exactly once with `+ - * /` and evaluate exactly to 24. At every node the operands of `+` and `*` are sorted, so commutative variants count once; associativity and algebraic identities are *not* collapsed (so `(a+b)+c` and `a+(b+c)` count separately). Division-by-zero branches are discarded.

**Bands** (configurable; contiguous, ascending, last open-ended):

| band | solution count | quota |
|---|---|---|
| hard | 1-4 | 34 |
| medium | 5-12 | 33 |
| easy | 13+ | 33 |

The manifest records seed, band boundaries, quotas and selected counts, per-puzzle solution count and band, excluded candidates, final puzzle ids, and the checksum.

**Checksum:** SHA-256 of the canonical JSON (sorted keys, 2-space indent, LF) of the puzzle list.

## Version history

- **2.0.0** (current): stratified sampling over difficulty bands; **the puzzle set changed**. sha256 `ef51ac4d718af8dd0987af15e9b65fd38880e33ee3a5c949c2e22ee525262dae`.
- 1.0.0 (superseded, never used in experiments): first 100 unique solvable candidates, unstratified. sha256 `7938e0979bb22c9de022868955349f570a5c4c97f3ff7ee0145c67982d3bcff4`.

## Regenerate / verify (PowerShell, repo root)

```powershell
tot-game24 generate-dataset
tot-game24 verify-dataset
```

This dataset is independent of the original paper's 4nums.com data and is not claimed to match it.
