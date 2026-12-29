# GPU preflight dry run — 2026-12-29

**This preflight is read-only and does not authorize spending or training.** No paid GPU, free-session allocation, sign-up, terms acceptance, dependency installation, model download, optimizer step, private data transfer, adapter creation, promotion or deployment occurred. No runtime/gate/default/threshold or existing trainer/config change was made.

Baseline: checked out `d78dc7ada233451ccc75dc4500783a12bccdf65b` (main after PR #116), on a dedicated branch. The reviewed refinement remains in draft PR #111 at `756d167160c0edfa8ecfe737e214bdff99732b72`; no merge of that draft was performed. Its recorded config SHA-256 is `41121b1527d42f7547400384d53293fa04efb2a9d98219f3b65e3ceb0def9a98`, base `Qwen/Qwen3-4B-Instruct-2507` at immutable revision `cdbee75f17c01a7cc42f958dc650907174af0554`, native BF16 NF4/double quant, one visible CUDA GPU with actual config `min_vram_gb=16.0` (17,179,869,184 bytes), manual promotion. The original draft trainer preflight independently exited 1 on the Intel Mac because CUDA was unavailable; it was not executed as training.

## Actual local observations (not mocks)

Host: macOS/Darwin x86_64, Python 3.14.7 default; Python 3.11.18 available. Torch, bitsandbytes, transformers, peft imports unavailable; `nvidia-smi` absent. Main has no reviewed phase-03 config/status. Neither the public checkpoint nor tokenizer snapshot is cached at the inspected default immutable revision. No GPU hardware or dependency allocation occurred.

| Check | Default main (`python3 scripts/gpu_preflight.py`) | Explicit authorized local reviewed config (`python3.11 -B ... --config … --status … --checkpoint-dir … --json-only`) |
| --- | --- | --- |
| C1 | PASS Python 3.14.7 | PASS Python 3.11.18 |
| C2 | BLOCKED `ModuleNotFoundError: No module named 'torch'` | BLOCKED same |
| C3 | BLOCKED CUDA cannot be inspected; torch absent | BLOCKED same |
| C4 | BLOCKED CUDA prerequisite unavailable | BLOCKED same |
| C5 | BLOCKED native BF16 unverified | BLOCKED same |
| C6 | BLOCKED device memory unverified | BLOCKED same |
| C7 | BLOCKED `ModuleNotFoundError: No module named 'bitsandbytes'` | BLOCKED same |
| C8 | BLOCKED `ModuleNotFoundError: No module named 'transformers'` | BLOCKED same |
| C9 | BLOCKED `ModuleNotFoundError: No module named 'peft'` | BLOCKED same |
| C10 | FAIL reviewed config absent; no digest | PASS recorded config SHA-256 above |
| C11 | BLOCKED no config bytes for trusted comparison | PASS config, status digest and immutable reviewed pin agree |
| C12 | BLOCKED not evaluated after unavailable config | PASS pinned model and revision match |
| C13 | BLOCKED not evaluated | BLOCKED immutable local snapshot missing; network disabled |
| C14 | BLOCKED not evaluated | BLOCKED local pinned tokenizer/config files absent |
| C15 | BLOCKED not evaluated | PASS declared private dataset parent and file stat only; contents not opened |
| C16 | BLOCKED not evaluated | PASS checkpoint filesystem 280.56 GiB free / conservative 30 GiB preflight minimum |
| C17 | BLOCKED not evaluated | PASS optional process query skipped because `nvidia-smi` absent; no readiness implied |

Default JSON result metadata: `overall=BLOCKED`, `exit_code=1`, `config_path=reports/refinement/phase-03-training-config.json`, `config_sha256=null`, `generated_at=2026-12-29T13:31:29.821038+00:00`; 1 PASS, 1 FAIL, 15 BLOCKED. Explicit authorized local reviewed-config JSON metadata: `overall=BLOCKED`, `exit_code=1`, `config_path=[private reviewed config]` (redacted), verified digest as above, `generated_at=2026-12-29T13:31:30.300604+00:00`; 7 PASS, 10 BLOCKED. No private path or dataset contents are recorded here. The local reviewer/config files were not copied or amended. A PASS for C15 would not prove content/provenance correctness; the existing draft trainer `--validate-only` must independently check all private companion input hashes, candidate leakage and actual GPU prerequisites before any owner-approved training invocation.

## Reproduction and verification

- `python3 scripts/gpu_preflight.py --help`: exit 0.
- `python3 scripts/gpu_preflight.py`: exit 1 (actual default host BLOCKED; explicit C10 FAIL due to missing reviewed config). `find . -path ./.git -prune -o -print | LC_ALL=C sort | shasum -a 256` before/after identical `490ebe2ea092186c7b0cd5a8bb4fcf2564ef10420003754a45074dbc869df712`. Output captured outside the repository. Default only reads; no `--report`, no optional network. The explicit authorized reviewed-config command in [the runbook](../../docs/hardware/gpu-preflight-runbook.md) exited 1 with JSON-only stdout, as above.
- `python3 -B -m unittest discover -s tests -p test_gpu_preflight.py -v`: 19 tests passed, exit 0 (0.192 s). Simulated single 24 GiB BF16-capable GPU passes; actual T4-class capability, emulation-only BF16, known non-NVIDIA identity, two GPUs, low VRAM, config/status integrity/absence and declared dataset-file absence fail closed. Snapshot test verifies before/after directory paths, file byte hashes, and mtimes in synthetic fixture; private fixture file-open guard passes. Mock HTTP 200/404 status and absence of default networking verified; the real optional network flag was NOT used. Simulated success is not an actual hardware result.
- `python3 -B -m unittest discover -s tests -v`: 426 tests run, 3 skipped, 0 failures, exit 0. This is the 407-test baseline plus 19 preflight tests.
- `PYTHONPYCACHEPREFIX=<isolated-temp-cache> python3 -m compileall -q src tests scripts deploy`: exit 0, no repository cache output.
- `git diff --check`: exit 0; scoped files only (`scripts/gpu_preflight.py`, `tests/test_gpu_preflight.py`, `docs/hardware/gpu-preflight-runbook.md`, `reports/reliability/gpu-preflight-dry-run.md`).
- Source audit: CUDA usage is limited to availability, device count/name, device capability, native BF16 and properties queries. The one subprocess is read-only `nvidia-smi` PID query. `probe_network()` is guarded by opt-in `args.check_network`, uses only pinned public immutable metadata; no authorization header or download. The only explicit output-file open uses exclusive mode `x` and requires `--report`. The script's default imports set offline Hugging Face flags and suppress bytecode output; all raw package output is excluded from the JSON.

## Decision

**BLOCKED; no training permitted by this utility.** An existing eligible no-cost host, actual installed pinned CUDA dependencies, local verified immutable model/tokenizer snapshot, and authorized existing private inputs remain prerequisites. No human review, live evaluation, release decision or adapter promotion was performed. This is only a readiness report. The default and explicit host checks honestly fail closed; no fallback, paid GPU provision or fake test evidence was used.
