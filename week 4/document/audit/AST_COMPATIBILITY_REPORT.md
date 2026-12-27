# Week 4 AST regression compatibility

Updated 2026-10-10, in the Week 4 folder only. ZIPs, Week 4.5, simulation
outputs, the core algorithm and threshold were not modified.

The previous regression test hashed `ast.dump()` output. Python 3.12 and
3.13 display empty AST fields differently, causing a false failure despite
identical core source bytes.

`tests/ast_fingerprint.py` now serializes AST nodes to canonical JSON with
sorted field keys, explicit node types, no location attributes, and omitted
empty optional fields/lists. Significant changes to operators, literals,
identifiers and nonempty structures still change the fingerprint.

The one-time fixture migration verified the original Python 3.13 hashes of
all nine frozen nodes and the original full core SHA-256 before changing
the fingerprint format. Historical hashes remain in the fixture; defaults
and seeded numerical controls are unchanged. Core SHA-256 remains:

`75c3e35a17d8c237a6c98f1b43ecb3757fb78e1a14ec50e791ef17d06008eafe`

Verification:

- Python 3.12.11: all 4 dependency-free AST tests pass, including the nine
  real core fingerprints, empty-field/field-order normalization, ignored
  whitespace/comments/locations, and detection of meaningful code changes.
  Log: `tests_ast_python312.log`.
- Python 3.13.2: all 33 tests pass, including the original 29 contracts and
  the 4 additional AST tests. Log: `tests_python313_ast_fix.log`.
- The full scientific suite was not run on the local Python 3.12 runtime,
  which has no NumPy/SciPy installed. The formerly failing AST comparison
  itself was executed successfully on that runtime.

Runner behavior is unchanged. README now explicitly recommends
`--figures-only --skip-expectation-check` for redrawing saved results without
rerunning the default 1,000-history expectation diagnostic.

The cumulative false-exclusion baseline remains 56.1 legitimate
agent-rounds/trial; no threshold retuning was performed.
