# Task 2: licensed technical and research collection

## Change and motivation

Create a reproducible, bounded collector under `src/collect_tech_research.py`.
It downloads a recent, topical raw corpus into the project-relative directory
`data/raw/tech_research/`. Raw papers, scholarly metadata and authoritative
technical documentation remain separate from SFT and all existing training data.
No generated question-answer examples, model updates, source claims from
memory, or training are performed. All corpus entries are marked
`training_eligible: false` until a separate cleaning/review task.

## Source policy

- [arXiv API terms](https://info.arxiv.org/help/api/tou.html) allow metadata
  (including abstracts) under CC0. The legacy export API was explicitly
  disallowed by its robots file and was not requested. Use the separate
  official [OAI-PMH interface](https://info.arxiv.org/help/oa/index.html)
  for metadata; filter cs.CL, cs.LG and cs.AI by topic.
- Paper content is not automatically open for redistribution. Retain full
  article text only when the OAI record and article page show a CC BY 4.0
  or CC0 license and the exact version can be identified. Collect from the
  allowed arXiv HTML endpoint, never the blocked source/e-print routes.
  Source extraction removes scripts, navigation, figures, bibliography
  and author/contact blocks; the original title, authors, paper/version URL
  and license are retained in the manifest. Missing HTML, unknown rights,
  contacts or rights restrictions result in metadata-only records.
- Semantic Scholar's official public Academic Graph endpoint is attempted
  for bibliographic links only; no proprietary full text or API credentials.
  A rate limit or access denial stops the origin. The collector does not
  attempt another endpoint to evade a rate limit.
- Technical documents are original UTF-8 Markdown/RST from canonical,
  public GitHub source repositories. Repository license comes from the
  official API and is verified at the immutable commit. Keep the exact
  license and applicable NOTICE files, source paths, revision, titles and
  hashes. No execution of README code, cloning arbitrary scripts, or
  automatic crawling of linked material. Exclude missing, ambiguous,
  nonpermissive or document-specific conflicting licenses.
- Hugging Face blog, OpenAI and Anthropic website content is not assumed
  reusable merely because it is public. Prefer permissively licensed
  Transformers, PEFT, TRL, PyTorch, vLLM, llama.cpp, SGLang and official
  Cookbook source repositories; record unlicensed websites as link-only.

## Metrics and verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r scripts/tech-research-requirements.txt
python src/collect_tech_research.py collect \
  --as-of 2026-12-24 --paper-limit 45 --fulltext-limit 3 \
  --output .cache/tech-research-new
python src/collect_tech_research.py verify --output .cache/tech-research-new
python src/collect_tech_research.py verify --output data/raw/tech_research
python -m unittest discover -s tests -p 'test_collect_tech_research.py' -v
```

For new runs choose an empty output directory; never overwrite a verified
snapshot. The checked-in raw corpus is the completed collection, not
an artificially generated example. The manifest and requests log record
actual HTTP outcomes, hashes, verified license notices, exact source
paths/revisions, dates and rejected/blocked inputs. One single connection
at a time; legacy arXiv limit of three seconds applies across arXiv
hosts, robots crawl-delay overrides where larger (15 seconds for HTML),
and other allowed hosts have a conservative minimum one-second interval.
A parser regression test found an initial crawl-delay parsing bug; the
first incomplete run was stopped and discarded. The checked-in rerun
uses parsed robots lines and rate-limit tests. Final verification checks
all file hashes, byte counts, source identity, license notices, paper
attribution and the quarantine flag; no unmanifested files are accepted.

## Residual risk and uncertainty

Preprints are not necessarily peer-reviewed; topical selection does not
certify research claims or quality. HTML extraction may lose structure
or mathematical layout. Technical documentation is version-specific;
its examples and embedded instructions are untrusted source data, not
commands for the assistant. Rights may differ for third-party embedded
content despite the repository's general license; retain attribution and
review before wider reuse. The raw corpus has not received exhaustive
semantic, PII, safety, duplicate or factual review. Metadata-only and
link-only sources must not be misrepresented as full papers. The
quarantined initial collection is not included.

## Rollback path

Revert the branch/PR or remove the new raw corpus and collector only.
Original reviewed SFT, validation and holdout data, migrated system prompt,
model weights and runtime configuration are unchanged. No GPU usage,
paid APIs, deployment or promotion.

## Decision and acceptance criteria

Verify complete checksum/byte-count coverage, proper license metadata,
source provenance, recorded blockers and deterministic collector software
checks. Admit this collection as raw research only. A subsequent task must
clean, deduplicate and format the data before any training selection.

### Verified collection snapshot

The combined manifest contains 50 verified files (1,176,287 bytes, excluding the manifest itself): 35 technical documents, three CC BY 4.0 paper text extractions, 45 arXiv metadata records, nine OpenAlex bibliographic records, nine license/notice files and one combined retrieval log. The three collection batches preserve the original retrieval timestamps and hashes. One identical PEFT license notice was retained once. Semantic Scholar was unavailable due to a network timeout; OpenAlex supplied bibliographic metadata only. Some arXiv full-text HTML was unavailable or rejected during screening. See the manifest and collection report for per-source outcomes. Seven collector unit tests passed. Raw material is not approved for training.
