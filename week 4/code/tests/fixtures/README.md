# Frozen Week 4 baseline

`week4_baseline.json` was captured from the existing Week 4 core before the
standalone, interval and expectation fixes. No previous-week source was read.
It includes current defaults, AST hashes of allocation/valuation/attacker
functions, and seeded 40-round numerical controls (none/oracle/truthful).
Tests read only this bundled file and local sources. These checks preserve the
current Week 4 baseline; they do not claim a new comparison with older source.
Do not regenerate this fixture automatically during testing.

AST fingerprints now use `canonical-json-omit-empty-fields-v1`, implemented
in `tests/ast_fingerprint.py`. The serializer preserves node types and nonempty
fields, excludes location attributes, omits empty optional fields/lists, and
sorts field keys. It does not depend on `ast.dump()` formatting, which differs
between Python 3.12 and 3.13. All nine fingerprints were verified on both.

Before this one-time format migration, the core byte hash and all original
Python 3.13 AST hashes were checked against the frozen fixture. Original hashes
remain in `legacy_ast_sha256_python313`; defaults and numerical control data
are unchanged. The core was not edited.
