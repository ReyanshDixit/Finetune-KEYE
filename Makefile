PYTHON ?= python3
BENCH_DIR ?=
SECURITY_DIR ?= .cache/security
TUNING ?= compact
RELEASE_BENCH_DIR ?= benchmarks/measurements

.PHONY: bench bench-live bench-release eval-security

bench:
	@set -e; dir="$(BENCH_DIR)"; if [ -z "$$dir" ]; then mkdir -p .cache/benchmarks; dir=$$(mktemp -d .cache/benchmarks/run-XXXXXXXX); fi; \
	$(PYTHON) -m benchmarks run --mode fixture --output "$$dir/fixture"; \
	$(PYTHON) -m benchmarks compare "$$dir/fixture/report.json" "$$dir/fixture/report.json"; \
	printf 'Fixture reports: %s\n' "$$dir"

bench-live:
	@set -e; dir="$(BENCH_DIR)"; if [ -z "$$dir" ]; then mkdir -p .cache/benchmarks; dir=$$(mktemp -d .cache/benchmarks/run-XXXXXXXX); fi; \
	$(PYTHON) -m benchmarks run --mode live --tuning baseline --execute --confirm-idle --output "$$dir/baseline"; \
	$(PYTHON) -m benchmarks run --mode live --tuning "$(TUNING)" --execute --confirm-idle --output "$$dir/candidate"; \
	$(PYTHON) -m benchmarks compare "$$dir/baseline/report.json" "$$dir/candidate/report.json"; \
	printf 'Live reports: %s\n' "$$dir"

bench-release:
	$(PYTHON) scripts/check_live_benchmark.py "$(RELEASE_BENCH_DIR)/baseline.json" "$(RELEASE_BENCH_DIR)/candidate.json"
	$(PYTHON) -m benchmarks compare "$(RELEASE_BENCH_DIR)/baseline.json" "$(RELEASE_BENCH_DIR)/candidate.json" --max-regression-percent 10

eval-security:
	$(PYTHON) -m eval.security_eval --output-dir "$(SECURITY_DIR)"
