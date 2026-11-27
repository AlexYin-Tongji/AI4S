# PR: Knowledge Base V3 Redesign (CS-First Four-Tier Architecture, Autonomous Literature Tool & Context Projector)

- **Branch**: `feat/kb-v3-redesign` (branched from snapshot `dd6e94c` on `main`)
- **Scope**: Core Knowledge Base (`T0–T3`), Frozen Math Judge & Hash-Chain Snapshots (`anchor/`), Autonomous Literature Search & Full-Text Tool (`m0/`), Downstream Integration (`m1–m5`), Web API & Frontend Workbench (`ui/`), and V3 Unit/API Tests (`tests/`).

---

## Motivation

In an LLM-driven Scientific RSI system, the deterministic levers we fully control are **(1) the Knowledge Base architecture & mathematical update rules** and **(2) how KB state is projected into each downstream LLM's context window**.

Prior to this PR, the Knowledge Base had six architectural bottlenecks for broad Computer Science research:
1. **T0 starting premises** had inconsistent cross-paper notation, forced formulaic axioms, lacked a compact directly-injectable prompt block, and were locked as a single immutable row with no human-signed upgrade path (`v1 -> v2`).
2. **T1 PAG** relied on flat star skeletons, carried a survey-oriented `ParameterCluster` (which also mixed `IN_SILICO` and `EMPIRICAL` counts), and lacked structured empirical/claim-level provenance and true bi-temporal + checkpointed replay.
3. **T2 Hypothesis Ledger** was fragmented across 4 tables and over-constrained by bureaucratic multi-hypothesis rules instead of treating hypotheses cleanly as graph-anchored falsifiable PAG patch proposals.
4. **T3 Literature Layer** only read short abstracts, used static pre-planned queries instead of autonomous tool-driven citation snowballing, rejected grey literature outright, and lacked cached cross-lingual synonym bridging.
5. **Spatial & Temporal Provenance** had broken links (no claim-level/experiment-level refs on T1, no hypothesis-level grounding, no 4-tier Merkle snapshots or cross-epoch diffs).
6. **LLM Context Injection** was ad-hoc per module rather than governed by a unified, stage-isolated Context Projector.

---

## Summary of Changes

### 1. Frozen Anchor Math Engine, Hash-Chain Snapshots & CaMeL Guardrails
- **`src/rsi/types.py`**: Added V3 CS-first enums (`VariableRole`: `design`/`mechanism`/`regime`/`metric` with backward-compatible helpers, `RelationKind`, `EffectSign`, `ReadingDepth`, `SourceTier`, `ClaimType`, `PremiseType`, `IssueKind`, `IssueStatus`, `HypothesisStatus`, `PAGEndpoint.REFUTED ("x")`, `VerificationStatus.GREY_VERIFIED`, `ActionKind.REVISE_CHARTER` & `EXECUTE_ANOMALY_SEARCH`).
- **`src/rsi/anchor/math_engine.py`**: Added deterministic Frozen Math Engine judges (zero LLM or manual weight override):
  - `compute_cs_literature_evidence()` (explicitly discounts `ABSTRACT_ONLY` at `0.35` vs `FULL_TEXT` at `1.0`).
  - `compute_cs_empirical_evidence_strength()` (maps CS effect size + replicate stability to standardized evidence strength, separating proxy/in-silico from empirical).
  - `evaluate_pag_edge_math()` (strict authority order `EMPIRICAL > IN_SILICO > LITERATURE_ONLY`, rMAP automatic discounting of conflicting literature, deterministic PAG endpoint upgrades/refutations, and automatic `recommend_regime_split` flagging).
- **`src/rsi/anchor/ledger.py`**: Upgraded `immutable_snapshots` to store per-layer Merkle hashes (`t0`, `t1`, `t2`, `t3`, `vault`) and compact materialized 4-tier state snapshots (`list_snapshots`, `get_snapshot_state`).
- **`src/rsi/anchor/citation_verifier.py` & `camel_guard.py`**: Added Semantic Scholar catalog recognition, graded grey-literature URL verification (`GREY_VERIFIED`), M1 quota-capped anomaly search permission, ANCHOR `REVISE_CHARTER` permission, and V3 lightweight hypothesis card invariants.

### 2. Four-Tier V3 Knowledge Base, Context Projector & Bidirectional Lineage
- **`src/rsi/kb/models.py`**: Added `ClaimRef`, `ExperimentRef`, `ProvenanceBundle`, `CanonicalTerm`, `EvalAnchor`, `T1StateDiff`, `ResearchIssue`, `PAGPatchProposal`, `HypothesisCard`, and enriched `VariableNode`, `CausalEdgeRecord`, `LiteratureSource` (PaperCard), and `EvidenceClaimTriple` (AtomicClaim).
- **`src/rsi/kb/t0_hardcore.py`**: Added `t0_glossary`, `t0_eval_anchor`, `t0_charter_versions`, automatic `compile_charter_prompt_block()` (600–1000 token Markdown prefix), and human-signed `revise_charter()` (`v1 -> v2`).
- **`src/rsi/kb/t1_causal_graph.py`**: Wired `_recompute_edge_view()` to the Frozen Math Judge, fixed `ParameterCluster` `sim_counts` vs `emp_counts` separation, added periodic `t1_checkpoints` for fast amortized replay, added true bi-temporal (`valid_era` / `regime_filter`) slicing, and added `diff_t1_states()`.
- **`src/rsi/kb/t2_ledger.py`**: Added unified `t2_issues` (`ResearchIssue`) and `t2_hypotheses` (`HypothesisCard`) tables with SHA-256 preregistration lock, audit appending, and `resolve_issue` / `resolve_conflict` / `resolve_anomaly` closing paths.
- **`src/rsi/kb/t3_cold_pool.py`**: Added reading-depth weighted ESS, cached HippoRAG-2 graph with CS bilingual synonym bridging, and content-hashed ledger records.
- **`src/rsi/kb/projector.py` (NEW)**: Implemented `KnowledgeContextProjector` with 5 atomic views (`V1_T0_CHARTER`, `V2_T1_GLOBAL`, `V3_T1_LOCAL_SPATIAL`, `V4_TEMPORAL_DELTA`, `V5_T3_SPARSE`) and stage-isolated `project_for_stage()` (`M1_FRAME`, `M2_PROPOSE`, `M3_DESIGN`, `M5_AUDIT`, `M5_REFINE`).
- **`src/rsi/kb/lineage.py` (NEW)**: Implemented `trace_entity_lineage()` for bidirectional spatial provenance across `T3 PaperCard/AtomicClaim <-> T1 Node/Edge <-> T2 Issue/Hypothesis`.
- **`src/rsi/kb/manager.py`**: Added `freeze_epoch_snapshot()`, `diff_epochs()`, `trace_lineage()`, and `self.projector`.

### 3. Autonomous Literature Search & Full-Text Tool + Bottom-Up M0 & Inner-Loop Integration
- **`src/rsi/m0/literature_tool.py` (NEW)**: Built `AutonomousLiteratureTool` + `FullTextPaperFetcher` (arXiv HTML/OA section extraction, OpenAlex citation snowballing, CaMeL Q-LLM PaperCard/AtomicClaim distillation).
- **`src/rsi/m0/search_providers.py`**: Added `SemanticScholarSearchProvider` and OpenAlex backward/forward citation snowballing (`fetch_works_by_ids`, `fetch_citing_works`).
- **`src/rsi/m0/bootstrapper.py`, `hag.py`, `prompts.py`, `schemas.py`**: Upgraded M0 to bottom-up `T3 PaperCards -> T1 Multi-Hop PAG with ClaimRefs -> T0 Glossary/Premises/EvalAnchor -> T2 ResearchIssues`.
- **`src/rsi/m1–m5`**: Integrated `compiled_prompt_block` and `KnowledgeContextProjector`, synchronized V3 `HypothesisCard`s with fine-grained `grounded_in` provenance, attached `ExperimentRef` on M5 empirical updates, auto-resolved converged issues/anomalies, flagged math-engine regime splits, and froze post-audit 4-tier epoch checkpoints.

### 4. Web API & Frontend Workbench Updates
- **`src/rsi/ui/server.py`**: Enhanced `GET /api/projects/{id}/kb` (bi-temporal filters, `snapshots`, `t1_diff_from_v0`, T0 glossary/compiled prompt, T2 issues/hypotheses) and added:
  - `GET /api/projects/{id}/kb/lineage/{entity_id}`
  - `GET /api/projects/{id}/kb/project`
  - `GET /api/projects/{id}/kb/diff`
  - `POST /api/projects/{id}/t0/revise-charter`
- **`src/rsi/ui/static/index.html`, `app.js`, `research-labels.js`**: Updated KB studio tabs, multi-hop CS SVG layout (`design -> mechanism -> metric` + `regime`), Evolution Diff & Merkle Snapshot panel, Context Projector preview drawer, T0 Glossary & Compiled Prompt Block viewer, T2 unified Issues & Hypothesis Cards, T3 reading-depth & claim-location badges, and one-click Bidirectional Spatial Lineage drawer.

---

## Verification

- Full Python test suite (`uv run pytest`): all legacy tests + new V3 unit/API suite (`tests/unit/test_kb_v3_cs_redesign.py`) passing.
- Frontend JS unit tests (`node --test tests/ui/*.test.cjs`): verified passing.
