# FMM-JEPA formal library

The project uses Lean 4.28.0 and the matching Mathlib release at commit `8f9d9cff6bd728b17a24e163c9402775d9e6a365`. `lake-manifest.json` pins every Lean dependency, including LeanSearchClient and Plausible. The build was tested with Elan 4.1.2 and Lake 5.0.0 from the pinned Lean toolchain. The project's `.lake/` directory is disposable.

## Build and inspect

Start inside `research/formal` with Elan's `lake` and `lean` on `PATH`. On a fresh checkout, use the public Mathlib cache before building.

```sh
lake exe cache get
lake build
lake env lean ../verification/Audit.lean
```

For an individual declaration, run the following command after the build.

```sh
printf 'import FMMJEPA\n#print FMMJEPA.max_neighbors\n#print axioms FMMJEPA.max_neighbors\n' | lake env lean --stdin
```

For proof development, `lake env lean FMMJEPA/Geometry.lean` prints compiler diagnostics. The `trace_state` tactic displays a pending goal. `exact?`, `apply?`, `#check` and local `rg` searches work offline. `lake env lean --server` starts the Lean language server. The library stores finite tensors as indexed real-valued functions. Each theorem concerns the declared exact-real model and its explicit hypotheses. PyTorch and Triton checks supply separate numerical evidence.

## Project-scoped Codex editor

Open Codex at the repository root. The project `.codex/config.toml` launches the Lean MCP server over standard input and output and binds it to `research/formal`. In a trusted checkout, start a new Codex session after installing `uv`. The editor uses the tested uv 0.9.27 and CPython 3.12.3 pins. To prepare it from the repository root, run `uv sync --locked --project research/formal/editor`. The package and its transitive dependencies are pinned in `editor/uv.lock`.

The MCP tools include `lean_goal`, `lean_hover_info`, `lean_diagnostic_messages`, `lean_local_search` and `lean_verify`. Paths supplied to them are relative to `research/formal`, such as `FMMJEPA/Geometry.lean`. Editors and MCP are optional for the verification commands above.
