# How a theorem enters the verified set

Run from the repository root with Git history and Python's `nbclient` and `ipykernel` installed. Elan selects `research/formal/lean-toolchain` automatically from that project's directory. Install the pinned dependency cache on a fresh machine, then run the notebook. CI runs the same commands with a read-only token.

```console
(cd research/formal && lake exe cache get)
jupyter execute --timeout=1500 research/verification/verify_formal.ipynb
```

A pull request checks against the actual target branch commit. A push to `main` checks against the previous commit recorded in the event. For an explicit local comparison use `FMM_FORMAL_BASE=<base-commit> jupyter execute --timeout=1500 research/verification/verify_formal.ipynb`. The default local base is `HEAD` and therefore detects working-tree edits. Git history must contain the architecture freeze commit and the supplied base. CI retains `research/reports/formal_verification.json` as a per-run artifact. The report includes the checked source hashes because a local receipt can be produced before committing the source.

## Roles and evidence

1. The mathematical researcher records the intended statement, explicit assumptions and supporting source. The formalisation author writes a Lean declaration in a module imported by `FMMJEPA.lean`. Keep open questions in the separate conjecture registry.
2. A second reviewer reads the proposition and referenced definitions, compares them with the frozen implementation, and attempts counterexamples. The claim record identifies both roles, the boundary cases and any finite-precision or modelling qualifications. A passing build cannot establish novelty, statistical validity or hardware conformance.
3. Set `FMM_FORMAL_INVENTORY=/tmp/fmm-observed.json` for a proposed entry. The notebook emits the kernel-derived statement, dependencies and fingerprint **before** checking the registry; the expected missing-entry error retains the proposal for review. Register the reviewed result in `research/registry/theorems.json`. Submit code, review and registry together for a new claim.
4. For an accepted statement change, first submit a separate mathematical amendment in `research/registry/statement_changes.json`. Use the `accepted_claim_sha256` from the receipt, which binds the formal statement, informal statement and assumptions. Each entry records `id`, `from_sha256`, `to_sha256` (JSON null for retirement), `justification`, `author` and an independent `reviewer`. After that amendment is accepted, apply the change in a subsequent revision. CI reads authorizations only from its immutable comparison base. Changing the implementation of a definition under the same theorem also requires review when this changes its kernel fingerprint. The statement fingerprint also binds the pinned toolchain and dependency revisions.
5. The notebook checks actual elaborated declarations, every transitive axiom, the pinned architecture files, precise tests of the historical-change guard and finite mathematical reference cases. The separate CPU workflow exercises the public implementation with `notebooks/07_validate_tiled_training.ipynb` and checks the independent analytic gradient/rank oracle in `research/verification/numerical_reference.ipynb`. Recorded historical A100 results are traceable through the frozen receipt. The repository's normal review permissions protect amendments to the audit and its initial baseline. Reviewers entered in JSON are an audit trail, not authenticated signatures.

## Interpreting a passing result

The formal model uses exact real, rational or natural-number arithmetic. The global denominator is untouched on a valid query in the frozen implementation. The epsilon in its learned feature map acts in the normalization of vectors. Rounded tensor operations, actual GPU dispatch, runtime costs, feature quality and generalization require their own evidence. The receipt reports transitive axioms for each registered theorem and checks internal project helpers against the same three-axiom allowlist.
