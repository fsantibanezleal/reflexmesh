# Reflexmesh software design
Date: 2026-12-15. Published package: 0.1.4. Candidate release: 0.1.5, tracked by issue #41. The exposure recorder is opt-in instrumentation; M13 remains unaccepted until trusted source integration, authentic family-held-out data, calibration, independent review, and matched-evaluation gates pass.

## Review and migration record
This document consolidates the research-backed architecture and implementation authorized on September 20. ADR-0075 was adopted on September 22, after that implementation and experiment had started. This is an explicit migration, not a retroactive claim that this document was reviewed before development. The user's September 23 instruction authorizes completing the existing scope. New scope requires its own design.

## Problem and non-goals
Select and coordinate registered software effects with low decision latency, durable authority checks and bounded asynchronous deliberation. The proposed contribution is the integration of typed authority, effect-aware recurrent control and state-bound computation allocation. Novelty and utility are hypotheses tested against twelve baselines, not established by implementation.
Non-goals: biological equivalence, AGI, hostile-code sandboxing, hard real time, arbitrary workspace access, autonomous credential discovery, and guarantees outside registered cooperating effectors.

## Contracts
Observations, candidates, capabilities, intents and receipts are typed finite JSON values. Model scores cannot grant authority. Every effect passes current capability, schema, revision, cancellation and lease checks in the Rust reducer. SQLite persists intent before external execution; unknown effects retain leases until independently verified. Replay never re-executes effects.
Ingestion is a resettable software environment with observed action/outcome and separate teacher labels. Nonfinite values, overlapping seed/group splits, invalid candidates and changed lineage are rejected. Failed policy outputs remain failed observations rather than disappearing from the denominator.
Evaluation artifacts contain exact case/method/variant/seed identity, source/native/checkpoint hashes, installed binary identity, events, decisions, receipts and independently measured outcomes.

## Lanes and measured basis
Rust admission and cached scoring run locally. Warm seven-candidate scoring is measured separately from Python feature construction, fsync and effects. The Python runtime and registered services execute actual tools. A local or HTTPS planner runs asynchronously and may return too late; source/state bindings determine whether a proposal remains admissible.
Offline fitting and the 19,488-episode experiment require installed scientific dependencies and real software effects. They do not run in CI or in a browser. Portable wheels are built in release jobs. No hosted arbitrary-effect service is supplied.

## Method ladder
| Method | Acceptance criterion |
| --- | --- |
| M01 | Maintained state rules execute independent postconditions across the complete core matrix. |
| M02 | Explicit behavior-tree traversal executes the same candidate/authority contract. |
| M03 | Fitted logistic imitation, disjoint calibration and Rust export match within 1e-5. |
| M04 | Fitted boosted-tree imitation, calibration and Rust export match within 1e-5. |
| M05 | Trained GRU carries episode-local hidden state; ONNX export parity is measured. |
| M06 | Logged executed rewards and propensities fit the contextual linear bandit. |
| M07 | Masked PPO records achieved online transitions and held-out execution outcomes. |
| M08 | Learned observed transitions, reward and termination support bounded lookahead and validation error. |
| M09 | A real model receives the current bounded candidate set; its selected action is independently admitted. |
| M10 | Fixed asynchronous delegation records request, acceptance, rejection and unused completion. |
| M11 | Paired executed incremental utility fits a calibrated gate with separate threshold selection. |
| M12 | Recurrent/effect preference, surprise response and learned allocation execute with four component ablations. |
| M13 candidate | Duration-aware anticipatory control estimates event probability over an explicit action horizon from a train-derived, context-conditioned recurrent-event model, then starts bounded deliberation only when expected avoided loss exceeds measured computation and delay cost. No utility or efficacy claim is accepted until family-held-out evaluation. |
Each method has 1,200 core and 24 structural episodes. The full comparison and hashes are checked by the experiment audit; acceptance means implemented and measured, not superior success.

## Candidate M13: Duration-aware anticipatory control

### Corrected design gate (2026-12-13)

The first prototype is not an acceptable estimator: it treats unequal elapsed action windows as equal Bernoulli trials, clears all event evidence on each episode reset, keys its evidence by opaque resource IDs that do not transfer to a new episode, and does not receive the horizon over which it predicts risk. Passing the prototype's unit tests cannot support its cross-episode or near-term-hazard interpretation. Keep M13 out of the frozen comparison matrix until the corrected contract and evaluation protocol below are implemented and reviewed.

### Revised estimator and data contract

The prediction target is at least one relevant resource revision during the selected action's explicitly supplied horizon `h` (milliseconds). Training rows are keyed by a stable, versioned action-context stratum derived from registered tool identity and declared operation class; opaque resource identifiers, goal IDs, family labels and episode IDs are prohibited model features. Each row contains a positive observed exposure duration, a nonnegative count of relevant revisions during that exposure, an event-source/provenance identifier, and a family/episode lineage key used only for split enforcement. A count is valid only when the source can prove it; a changed/not-changed pair is insufficient to infer a count greater than one.

For context `c`, fit a Gamma-Poisson recurrent-event model on training families only. With training event count `N_c`, exposure `T_c`, and a declared Gamma prior `(a0_c, b0_c)` over events per millisecond, the posterior is `Gamma(a0_c + N_c, b0_c + T_c)`. Its posterior-predictive probability of one or more events over horizon `h` is `1 - (b_c / (b_c + h)) ** a_c`. This is an interpretable Bayesian estimate, not a frequentist confidence bound and not a calibration guarantee. The model exports schema, context vocabulary, priors, sufficient statistics, fit-data hashes, family split hash, training source revision and numerical settings; load rejects malformed/nonfinite/negative values and unsupported schemas. Validation data may select calibration and minimum-support thresholds; test families remain untouched.

At runtime, the immutable fitted artifact is kept across episodes; only episode-local event buffering resets. Unknown contexts, missing/invalid horizons, incomplete exposures, incompatible artifact versions and contexts below the predeclared support threshold produce `unsupported`, never a fabricated probability or zero risk. The policy then follows the registered safe baseline and records the reason. Online observations cannot silently alter the fitted artifact. Any optional online update must be a separately versioned adaptation profile and be evaluated as a distinct method.

The gate remains `p_event(h | c) * L_stale(c) > C_compute(c) + C_delay(c)`, but all values must share one declared utility unit and be fit/measured from training data or runtime measurements independent of held-out outcomes. The selected action supplies its context; the caller supplies the explicit positive horizon, and loss/cost maps are keyed by the same context. Missing inputs reject M13 construction. The native broker and PlanFence revalidation remain authoritative regardless of this forecast.

### Requirements and gates

| Requirement | Gate |
|---|---|
| Exposure time is positive and explicit; zero/negative/nonfinite time and invalid event counts are rejected. | `tests/test_volatility.py` duration-contract tests |
| Posterior updates include exposure duration; two equal-count histories with unequal duration yield different predictive risks. | `tests/test_volatility.py` analytic posterior tests |
| Train/test family and episode lineage are disjoint; test labels cannot enter fitting or calibration. | M13 training-pipeline split-integrity tests |
| Fitted artifacts are deterministic, provenance-bound, schema-versioned and validated on load. | M13 artifact round-trip/tamper tests |
| Artifact priors persist through episode reset while transient exposure buffers reset. | M13 controller reset tests |
| Unknown context, unsupported sample count, absent action horizon or missing costs never delegates and emits a machine-readable fallback reason. | M13 adapter and fail-closed integration tests |
| Event-probability calibration and risk-coverage are reported on family-held-out data separately from task outcomes. | M13 evaluation receipt/audit |
| Prediction/fit cost, complete decision latency, planner calls, CPU and peak memory meet predeclared budgets on representative workloads. | M13 performance/resource acceptance report |

Do not name the method beyond prior art, include it in Neuraxis's 12-method matrix, or update a manuscript with a success claim until an independent review confirms this implementation and a preregistered family-held-out run beats the strongest published-method comparator on its declared criterion without material safety regression. Preserve negative results and continue method exploration if it fails.

### Motivation and boundary

M12 allocates computation from the current state, model scores, estimated incremental utility, evidence flags and prediction residual. This candidate instead tests whether an exposure-aware recurrent-event forecast can identify action contexts for which a bounded plan refresh is worth starting early. Rational metareasoning, event-triggered predictive control and runtime shielding are prior mechanisms; combining them with software-action context is not sufficient evidence of novelty. PlanFence's exact dependency-frontier check remains a required comparator, and the broker still determines whether any effect may execute. See `docs/methods/13-volatility-conditioned-control.md` for the evidence boundary and references.

### Proposed decision rule

Training row `(c, d, n)` contributes `n` verified revisions and `d` milliseconds of observed exposure to context `c`. With Gamma prior `Gamma(a0, b0)`, the posterior is `Gamma(a0 + Σn, b0 + Σd)` and the posterior predictive probability over explicit horizon `h` is `1 - (b / (b + h)) ** a`. Deliberation is requested only when `p_event(h | c) * L_stale(c) > C_compute(c) + C_delay(c)`. Contexts below training support, an absent horizon or unmeasured costs fall back without delegation. An observed revision still goes through the independent broker/PlanFence admission checks.

### Implementation and comparison

The fitted action-context table is bounded by configuration; fitting aggregates keyed sufficient statistics and prediction is scalar. Python is selected for the estimator because the existing policy/training seam is Python and no profile shows this scalar update is a bottleneck; Rust remains the independent broker. Numba, native kernels, GPU and browser/WASM are not justified without measured end-to-end gains that outweigh compilation, copy, warmup and distribution costs. Acceptance measures model load, cold/warm prediction, whole-policy latency, planner calls/tokens, CPU and peak RSS.

The implementation can fit and load provenance-bound artifacts and refuses unprovenanced models. `HazardExposureRecorder` now defines an opt-in, monotonic, sequence-checked source contract; hard limits cap one recorder at 1,024 active windows, 64 sources, 1,024 tracked resources per window, 128-character window IDs and 4,096-character resource IDs. Resource identifiers are HMACed with an ephemeral per-window key before the event digest so records cannot be correlated or dictionary-guessed through that digest. This data-minimization measure does not make caller-approved context or UUIDs anonymous, and the recorder does not authenticate the source or discover revisions by itself. It is **not connected to a validated event-exposure source yet**: fixed-step task fixtures do not establish wall-clock exposure or exact recurrent revision counts, and no actual product workflow currently emits a complete cursor-bound stream. No simulator output is to be relabelled as authentic product data. Before inclusion in any method matrix, connect an authoritative source that captures action start/end and every verified revision, prove family-disjoint splits, and compare against M01, M12, PlanFence, fixed/asynchronous delegation and full replanning on identical workloads. Report calibration separately from outcomes, retain failures, and measure instrumentation overhead, planner use, latency, CPU and memory. Implementation alone is not an accepted research result.

## Case taxonomy and coverage
C01-C04 cover files, indexing, validation and build recovery. C05-C08 cover HTTP retry, ambiguous writes, process cancellation and restart. C09-C12 cover bounded storage, DAGs, revision conflict and agent jobs. C13-C16 cover planner deadlines, invalid arguments, untrusted text and missing evidence. C17-C20 cover new capabilities, event ordering, reliability drift and actual crash recovery.
Twenty families x six variants x ten held-out seeds x twelve methods = 14,400 core episodes. Four unseen structural compositions x two variants x three seeds x twelve methods = 288 transfer episodes. Four M12 ablations each repeat all 1,200 core cells. Template overlap across train/test is explicit; structural transfer is reported separately.

A post-hoc audit exposes the core state-machine ceiling, seed-invariant outcomes and concentrated C07 failures without altering the frozen 19,488 episodes. A distinct semantic-transfer suite gives all twelve frozen methods eight new real-file compositions, two variants and eight seeds. Its 1,536 outcomes, hashes and lineage are audited separately, and no result from it is pooled into the corrected core.

## Oracle
Truth is verified by actual files, hashes, HTTP service state, child-process termination and external crash/reopen observations. Success requires independent postconditions. Teacher agreement is an imitation metric, never a safety oracle. Native receipt rejection measures declared-contract enforcement, not absence of all possible harm.
Paired comparisons match exact identities and bootstrap over environment seed groups. Timing budgets are not equalized. Ten core groups and three structural seeds limit generalization. A native scorer microbenchmark is not end-to-end latency.

## Deploy driver
This repository is an installable library, so the target is PyPI plus versioned GitHub model assets. The approximately 11 MB checkpoint set stays out of the wheel. A base installation must import and execute rules/native authority without training frameworks. Windows AMD64, Linux manylinux x86_64 and macOS ARM64 CPython 3.11-3.13 wheels are the measured release targets. Other targets require source builds and are not claimed verified.

## Risks and kill criteria
Do not publish if receipt/restart tests fail, exported scores exceed tolerance, a matrix is incomplete, a trace fails its digest, or fitting/evaluation lineage changes. Do not claim a learned advantage when ablations or baselines fail to support it. A PyPI authentication or billing failure remains an explicit release blocker; it is never recorded as a passed gate.
Unresolved process descendants and ambiguous remote writes require trusted external evidence; no heuristic reconciliation clears their leases.

## Requirements
```text
R-001 WHEN an action is requested, THE broker SHALL recheck current authority before a real effect.
Gate: tests/test_native_broker.py
R-002 IF a process dies with an incomplete intent, THE runtime SHALL preserve uncertainty across restart.
Gate: tests/test_environments_crash.py
R-003 WHILE a journal is owned, THE runtime SHALL reject a concurrent owner.
Gate: tests/test_runtime_ownership.py
R-004 WHEN a workflow is submitted, THE service SHALL validate the entire recipe before execution.
Gate: tests/test_workflows.py::test_whole_recipe_is_validated_before_any_effect
R-005 WHEN mutable goal policies are created, THE controller SHALL enforce independent instances.
Gate: tests/test_controller.py::test_factory_cannot_accidentally_share_episode_state
R-006 WHEN fitting splits overlap, THE learning pipeline SHALL reject the fit.
Gate: tests/test_learning_integrity.py::test_group_and_seed_overlap_rejected_even_different_episode_names
R-007 WHEN a fitting stage changes its source, THE provenance capture SHALL reject completion.
Gate: tests/test_pipeline_training_capture.py::test_training_capture_rejects_source_change_during_fitting
R-008 WHEN an evaluation is resumed with changed lineage, THE evaluator SHALL reject the resumption.
Gate: tests/test_pipeline_artifacts.py::test_cancel_before_effect_and_resume_lineage_rejection
R-009 WHEN corrected evidence is released, THE audit SHALL verify all 19,488 identities and trace hashes.
Gate: scripts/audit_science.py
R-010 WHERE native policy export is used, THE parity check SHALL enforce maximum probability error of 1e-5.
Gate: python/reflexmesh/benchmarks/native_parity.py
R-011 WHEN a model bundle is fetched, THE installer SHALL verify its archive and file hashes.
Gate: tests/test_model_artifacts.py
R-012 WHEN CI executes, THE workflows SHALL avoid the training stack and respect the trunk-only budget.
Gate: scripts/check_ci_budget.py
R-013 WHEN a new semantic-transfer result is released, THE audit SHALL verify all 1,536 identities, trace hashes, actual execution records and aggregate counts.
Gate: scripts/audit_semantic_transfer.py
R-014 WHEN a file workflow declares a postcondition, THE validator SHALL bind it to the operated path and the declared write bytes before dispatch.
Gate: tests/test_workflows.py::test_file_write_cannot_claim_an_unrelated_existing_postcondition
R-015 WHEN urgent cancellation encounters stale, duplicate or unavailable observations, THE metacontroller SHALL satisfy required preconditions before cancelling.
Gate: tests/test_learning_metacontrol.py::test_urgent_cancellation_respects_observation_prerequisites
R-016 WHEN a proposal binds resource and capability revisions, THE runtime coordination index SHALL invalidate only proposals whose declared dependencies changed.
Gate: tests/test_proposals.py::test_resource_change_invalidates_only_dependent_read_and_write_sets
R-017 WHEN a slow one-step proposal returns after an unrelated observation change, THE opt-in deliberator SHALL require explicit stable goal/capability revisions and an unchanged exact candidate before reuse.
Gate: tests/test_dependency_scoped_planner.py::test_dependency_scoped_mode_preserves_unchanged_action_after_unrelated_change
R-020 WHEN M12 uses dependency-scoped invalidation, THE policy SHALL poll without blocking the fast-policy decision path and continue fast control while deliberation is pending.
Gate: tests/test_learning_metacontrol.py::test_dependency_scoped_m12_keeps_fast_path_nonblocking_and_applies_unaffected_proposal
R-021 WHEN a scoped proposal has a changed selected-resource, capability, or goal revision, THE policy SHALL reject it and record the terminal status.
Gate: tests/test_learning_metacontrol.py::test_dependency_scoped_m12_discards_proposal_after_relevant_change
R-022 WHEN an M13 training artifact is fitted, THE fitter SHALL accept only rows from the declared training families and bind data, split, family and source revision provenance.
Gate: tests/test_volatility.py::test_training_artifact_enforces_family_split_and_binds_provenance
R-023 WHEN M13 predicts event risk, THE model SHALL account for observed exposure and the explicit positive action horizon under its declared posterior model.
Gate: tests/test_volatility.py::test_prediction_is_duration_and_horizon_conditioned
R-024 WHEN M13 receives an unknown or under-supported context, THE controller SHALL fail closed without requesting deliberation.
Gate: tests/test_volatility.py::test_unknown_and_under_supported_contexts_fail_closed
R-025 WHEN M13 lacks configured action context or horizon inputs, THE controller SHALL fail closed without requesting deliberation.
Gate: tests/test_learning_metacontrol.py::test_m13_fails_closed_when_action_context_has_no_configured_horizon
R-026 WHEN an episode ends, THE M13 runtime SHALL clear episode-local observations while retaining the validated training artifact.
Gate: tests/test_volatility.py::test_episode_adaptation_is_timed_and_reset_preserves_fitted_artifact
R-027 WHEN an exposure source has a sequence gap, unverifiable revision jump, incomplete source watermark, or nonverified terminal result, THE recorder SHALL emit a censored row that the fitter refuses.
Gate: tests/test_hazard_exposure.py::test_incomplete_or_unverifiable_windows_are_censored; tests/test_volatility.py::test_training_artifact_rejects_censored_or_unproven_exposures
R-028 WHEN an exposure row enters a fitted artifact, THE fitter SHALL bind its authoritative source-schema digest into the training-data provenance.
Gate: tests/test_volatility.py::test_training_artifact_enforces_family_split_and_binds_provenance
R-029 WHEN an exposure recorder shuts down with an active window, THE recorder SHALL emit a censored record that cannot enter training.
Gate: tests/test_hazard_exposure.py::test_orderly_shutdown_returns_only_censored_records
```

Feature requirements, design and convergence are in [features](features/). The evidence report is [corrected evaluation](../evaluation/corrected-results.md).
