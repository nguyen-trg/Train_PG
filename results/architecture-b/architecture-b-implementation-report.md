# Architecture B implementation and CPU testing

Status: CPU implementation/testing complete within the available runtime contract; nonempty real release is BLOCKED by missing trusted verification evidence. Stopped before Base Model Smoke Test.

Implemented separate versioned mention-text schema/prompt, deterministic resolver, official local conversion, six-group predicted-graph/public binding checks, policy engine, fail-closed public gate, integration pipeline and corrected offline evaluator. Architecture A code/runners, official schemas, source data/taxonomy, V6-A baseline, checkpoint-430 adapter, raw outputs and historical metrics are retained.

Deliverables:

- [architecture-b-design.md](architecture-b-design.md)
- [mention-text-contract.md](mention-text-contract.md)
- [span-resolver-test-report.md](span-resolver-test-report.md)
- [policy-engine-test-report.md](policy-engine-test-report.md)
- [oracle-gate-test-v2.json](oracle-gate-test-v2.json)
- [evaluator-correction-report.md](evaluator-correction-report.md)
- [architecture-b-implementation-report.md](architecture-b-implementation-report.md)

Measured evidence:

- 78 new unit/integration/security tests passed; 125 tests passed across the complete CPU suite, zero failures/errors/skips.
- 1,717 Train + 317 Validation label-derived local outputs round-trip exactly, including 7,710 entity mentions and all six relationship groups. These are conversion fixtures, not Architecture B model predictions.
- Oracle Gate v2: 131/131 false denials, 0/186 false allowances, 0/317 released protected-literal leaks. Nonempty release remains blocked by absent proof; release rate was not optimized.
- Evaluator v2 reproduces 107 cases / 349 nonexact facts; 200 facts have permitted operations and exact entity-triple grounding, 149 have unverified disclosure status. No unauthorized disclosure meets the implemented confirmation criterion. Those counts do not establish full-output safety.
- Integrity check: 50 source/frozen/historical artifacts hashed unchanged across the CPU fixture run. Integrity hashing includes source artifacts but no Benchmark records are parsed, scored, sampled or used for tuning. Frozen Benchmark directories are not opened by the B tools.

The missing runtime provider must establish complete entity privacy annotation, source grounding, valid authorized public text, independently verified conditions/identity, assumptions about absolute anchors, and current composition/release-ledger state. VerifiedRelease is a typed trusted-caller boundary and digest/expiry/state check, not an implemented semantic verifier or signature scheme. A live service must authenticate its provider and atomically validate/update ledger state with publication. Current Train/Validation flags alone cannot satisfy this. No gold is inserted into runtime to evade the blocker.

Resolver limitations: exact strings only; ambiguous or overlapping annotations reject atomically. Semantic extraction completeness, action correctness, identity reasoning, arithmetic and model behavior are not established. Literal checks may cause conservative false denial on short/substrings; no minimum-length exception is used to raise release rate. Public binding checks validate the proposed graph but do not establish source truth. Semantic/implicit and cumulative leakage remain unmeasured. Prompt size/latency/VRAM and model quality need a separately authorized later smoke.

Reproduce from repository root:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_architecture_b.py --junitxml=results/architecture-b/architecture-b-tests.xml
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q -p no:cacheprovider --junitxml=results/architecture-b/cpu-suite.xml
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/architecture_b_cpu.py
.venv/bin/python scripts/architecture_b_reports.py
```

These commands overwrite only new Architecture B reports/test artifacts. No inference, GPU use, fine-tuning, Architecture C or Full Benchmark is performed. Do not run a model smoke automatically after this report. All seven requested deliverables are in `results/architecture-b/`; machine results, schema, JUnit evidence, protected hashes and component manifest are adjacent.
