# Functional evaluation candidate coverage

Baseline: `cbae2ba78829692c85abdf833f38b08bcc666db2`. The existing verifier found eight historical test groups, compared with the production requirement of at least 20 per each of 11 programming languages (220 groups). The legacy corpus SHA-256 remains `a3de871594a45e0fb4185d5d4a4a0d7ca4e8381c3c3846c20d8f6ca571da6498`. This addition fills the **candidate count deficit only**; no old group is reclassified or counted as new execution evidence.

## Candidate and reference checks

| Language | Existing groups | New candidate groups | Fixture checks | Evidence |
|---|---:|---:|---:|---|
| Python | 3 | 17 | 65 | 65/65 reference exact stdout, Python 3.12.16 |
| JavaScript | 1 | 19 | 71 | 71/71 reference exact stdout, Node 24.24.0 permission mode |
| TypeScript | 1 | 19 | 73 | 73/73 reference exact stdout, Node native type stripping; `tsc --strict` unavailable |
| Rust | 1 | 19 | 60 | 19/19 compiled, 60/60 exact stdout, Rust 1.101.0 |
| Go | 1 | 19 | 63 | 19/19 compiled, 63/63 exact stdout, Go 1.27.5 |
| Java | 0 | 20 | 68 | 20 references compiled using Java 21 `jdk.compiler` module; 68/68 exact stdout |
| C | 0 | 20 | 77 | 77/77 trusted C17 reference exact stdout |
| C++ | 0 | 20 | 69 | 69/69 trusted C++17 reference exact stdout |
| Bash | 0 | 20 | 78 | 78/78 trusted Bash reference exact stdout |
| SQL | 1 | 19 | 57 | 57/57 SQLite synthetic, ordered typed result checks, query-only authorizer |
| HTML | 0 | 20 | 103 | 103/103 static HTMLParser structural assertions, no script execution |
| Total | 8 | 212 | 784 | 681 reference stdout/SQL checks and 103 static HTML checks |

All tasks are original synthetic candidates, explicitly excluded from existing training and evaluation ingestion. The reference checks exercised authored trusted source only, not model-generated code. Local Python/Node, C/C++/Bash and Java tests used bounded subprocesses, temporary directories, restricted environment and a network-restricted cloud workspace; the separate network namespace was unavailable and these runs do not attest safe execution of hostile generated programs. SQL uses in-memory synthetic tables and a read-only authorization boundary; HTML uses static structural checks, not browser rendering or A11y certification. Rust and Go independently authored expected-output oracles passed before compiling the final references. Official pinned compiler archives were then downloaded into isolated scratch (no system install/repository dependency) and verified before extraction: Go 1.27.5 linux/amd64 SHA-256 `174b28eaedab04ef98bf14ee72d24122d14f66fcde618c76028b61d9f88fff91` from [official metadata](https://go.dev/dl/?mode=json); Rust 1.101.0 official stable manifest dated 2026-12-24, rustc SHA-256 `e4b015cbd2cc8abd44ab79e97f813e9f6053069ef1cb3093829d2f25e1a6baed`, rust-std SHA-256 `6114df92459b012144a6cdefd7779549344a115cb145d55541a51cba7719b3b4` from [Rust distribution](https://static.rust-lang.org/dist/). Per-process seccomp blocked external socket/connect/io_uring operations, explicit socket-denial probe passed, Go modules/network disabled. Rust linker required internal socketpair; after restoring that internal operation all 19 Rust references were compiled and checked. Both Go/Rust trusted references passed all fixtures. These are reference checks, not hostile-input sandbox attestation. TypeScript native execution remains not a static typecheck.

The structural validator rejects invalid/duplicate JSON, incorrect IDs/counts, malformed fixture shapes, ambiguous duplicate fixture keys, oversized records and exact normalized task collisions. It produces per-file SHA-256 and a total count without evaluating code. Independent source samples found several cross-language instances of the same algorithmic concept (e.g., matrix transpose, rotation, edit distance, IPv4 validation). They support language coverage, not proof of semantic diversity. Sample review clarified C++ prefix input, JS safe integer bounds, TS short inputs, Rust target bounds and Go matrix magnitude; additionally explicit HTML fixture IDs/thead/tbody, SQL result alias and preceding-row ordering, and the minimum two ASCII digits for Luhn were clarified. The final critic review also clarified `ev2-rust-014` to request the length of the alternating contiguous substring, matching its existing reference and numeric fixtures. A subsequent HTML critic pass explicitly requested the native nav and its aria-label, label for-ID matching, the submit button type and meter min/max attributes where already checked by the fixtures. Existing references and fixture outputs were retained. Exact old-task overlap is zero; semantic/training-data independence and independent human review are not established.

## Verification

`python3 -B scripts/validate_functional_v2.py` — 212 rows / 784 fixtures, structural only. See [`functional-v2-structure.json`](functional-v2-structure.json) for exact final hashes. 13 focused structural tests (including the actual repository candidate corpus) passed, exit 0; repository checks are recorded in the PR. No generated model response was executed, scored, or promoted. Public candidate references are not a blind evaluation asset. The production gate must remain closed until independently accepted cases and pinned isolated language runners produce current-model execution evidence.
