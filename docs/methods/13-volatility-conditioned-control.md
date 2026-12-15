# Duration-aware anticipatory control (candidate)

**Status:** research candidate in [issue #41](https://github.com/fsantibanezleal/reflexmesh/issues/41). The corrected estimator, fail-closed adapter, and opt-in exposure-recorder contract are implemented. No trusted production event source, complete dataset, matched evaluation, independent family-held-out calibration, utility result, novelty result or superiority result exists. It is not part of the frozen Neuraxis method matrix.

## Question and contribution boundary

Can a controller use a train-derived, action-context-conditioned estimate of resource-revision risk over an explicit action horizon to begin bounded planning early, reduce critical-path recovery cost, and preserve the same effect safety as dependency revalidation alone?

This question is narrower than “use volatility to plan.” Rational metareasoning already values computation by expected changes in decision utility; event-triggered control already schedules updates from predicted state evolution; recurrent-event models account for exposure time; runtime shielding keeps hard safety constraints outside a reward optimizer. The current candidate combines these established ingredients with a proposed software-action context and bounded planner gate. That combination does not by itself establish novelty. PlanFence-style dependency checks and M12 remain required comparators; the Rust broker remains the final authority.

Relevant primary sources:

- S. Russell and E. Wefald, “Principles of Metareasoning,” *IJCAI*, 1989. [Proceedings](https://ijcai.org/proceedings/1989/180).
- K. Hashimoto et al., “Learning-Based Event-Triggered MPC With Gaussian Processes Under Terminal Constraints,” *IEEE Transactions on Cybernetics*, 55(4), 1512–1525, 2025. [DOI 10.1109/TCYB.2025.3536606](https://doi.org/10.1109/TCYB.2025.3536606).
- F. Alshiekh et al., “Safe Reinforcement Learning via Shielding,” *AAAI*, 2018. [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/11797).
- J. F. Lawless, “Regression Methods for Poisson Process Data,” *Journal of the American Statistical Association*, 82(399), 1987. [DOI 10.1080/01621459.1987.10478502](https://doi.org/10.1080/01621459.1987.10478502).
- A. M. Cook and D. S. Lawless, “Modelling recurrent events: a tutorial for analysis in epidemiology,” *International Journal of Epidemiology*, 44(1), 324–333, 2015. [DOI 10.1093/ije/dyu222](https://doi.org/10.1093/ije/dyu222).

These works motivate exposure-aware event modelling, not this candidate's efficacy. The implementation uses a simple homogeneous Gamma-Poisson model as a transparent baseline. Nonstationarity, competing risks, recurrent-event dependence and context drift may invalidate it; held-out calibration and alternative models are required before selecting it.

## Estimand and data contract

The target is the probability that one or more relevant resource revisions occur during a future action horizon `h > 0` milliseconds, conditional on a stable action context `c`. A training record contains:

| Field | Meaning | Validation |
|---|---|---|
| `family_id` | workflow family used only for split enforcement | nonempty; must belong to the declared training split |
| `episode_id` | episode lineage used only for audit and unique counts | nonempty |
| `context` | registered tool identity plus declared operation class | nonempty; no resource, goal, episode or family identifier |
| `duration_ms` | fully observed exposure time for that context | finite and strictly positive |
| `event_count` | verified relevant revisions during that exposure | integer, nonnegative; never inferred from a Boolean if multiple changes are possible |
| `source_schema_sha256` | digest of the authoritative event-source contract | lowercase 64-character SHA-256; included in the canonical training-data provenance |

Family IDs and episode IDs are not model features. The fitter rejects validation or test family rows, and requires at least three nonempty, pairwise-disjoint training families plus nonempty validation and test families and a full source Git SHA. Runtime support is checked per context for the minimum exposure count and independent-family count. The caller still owns the source dataset's split declaration; the artifact records its hashes and the code can only verify the rows it receives.

Opaque resource identifiers do not transfer across episodes and are never used as the prediction context. A context must come from the registered candidate tool and operation. New or under-supported contexts are unsupported. The adapter does not turn missing lineage, incomplete exposure or an absent action horizon into a zero-risk estimate.

## Estimator

For context `c`, let the training data contain `N_c` relevant revisions observed over total exposure `T_c`. With a declared Gamma prior over rate `lambda_c`, shape `a_0` and rate `b_0` (milliseconds), the posterior is:

```text
lambda_c | data ~ Gamma(a_0 + N_c, b_0 + T_c)
```

The posterior-predictive probability of one or more revisions in a future horizon `h` is:

```text
p_event(h | c, data) = 1 - (b_c / (b_c + h)) ** a_c
```

This is a Bayesian posterior-predictive mean under a homogeneous Poisson process mixed by a Gamma rate. It is not a Wilson bound, a frequentist confidence interval, a calibration guarantee or proof that the hazard is stationary. A longer observation exposure with the same event count changes the rate estimate; a longer prediction horizon raises the predicted event probability. Tests check both properties against the closed-form expression.

The runtime can record complete, explicitly timed episode exposures for contexts already present in the fitted artifact. Those observations update only a separate episode-local posterior. `reset_episode()` discards them while preserving the train-derived artifact. An unseen context cannot become a model prior through a convenient runtime observation. Artifact updates require a new fit, new hashes and a distinct evaluation.

## Value gate and safety

Given action-context-matched stale-loss `L`, measured computation cost `C_compute`, measured delay cost `C_delay`, and explicit horizon `h`, the candidate requests deliberation only when:

```text
p_event(h | c, data) * L(c) > C_compute(c) + C_delay(c)
```

All terms must share a declared utility unit. The caller supplies action horizon through the action's measured or otherwise justified `duration_ms` estimate, or a context-specific configured value. Missing context, horizon, loss or cost disables the request and emits a machine-readable fallback reason. A supported probability is an estimate, not a safety permission. The planner proposal still passes the normal candidate, deadline, dependency, capability, native-admission and postcondition checks. No action is authorized by this model.

## Implementation and operational constraints

The estimator is implemented in Python because its update and prediction use scalar arithmetic and keyed aggregates; the Rust broker is an independent enforcement boundary. A Numba, C++/Rust model kernel, GPU or WASM port would add build, warmup, copy and distribution costs without evidence that this estimator is the latency bottleneck. The acceptance profile must include import/model-load time, warm/cold prediction, complete controller latency, planner calls/tokens, CPU and peak RSS on representative context counts. The context table is explicitly bounded. No performance claim follows from language choice or arithmetic operation count.

`RevisionHazardModel.fit` is a low-level fitting primitive. Production use must fit through `fit_hazard_artifact`, which enforces the family-split manifest, validates record lineage, and binds training-data, split, training-family and source-revision hashes. M13 rejects a model without this receipt. Artifacts serialize deterministically with a schema version. They contain hashed stable contexts, posterior sufficient statistics, split provenance and optional episode-local observations.

The artifact fitter accepts only exposures explicitly marked `complete: true` with `censor_reason: null`. It rejects missing or malformed completion evidence and every censored exposure. Counting an incomplete observation window as complete exposure would bias the estimated revision rate downward; the completeness assertion is included in the canonical training rows and therefore in the training-data digest. This check enforces the row contract only: it does not authenticate the source adapter or prove that a caller's upstream completeness claim is true.

The package now provides `HazardExposureRecorder`, an opt-in in-memory contract for action-window sources. It uses a monotonic clock, requires complete ordered source streams and opening/closing watermarks, checks each relevant resource revision, and emits a censored row on a gap, revision jump, cancellation or unknown effect. Hard limits cap a recorder at 1,024 concurrent windows, 64 event sources and 1,024 tracked resources per window; window IDs are limited to 128 characters and resource IDs to 4,096 characters. It exports only caller-approved action context, opaque family/episode UUIDs, elapsed duration, count and content digests; resource IDs, prompts, arguments, outputs and wall-clock timestamps are not retained. Resource IDs are HMACed with an ephemeral per-window key before entering the event digest, preventing digest-based dictionary guessing and cross-window correlation. This is data minimization, not anonymity: callers remain responsible for keeping the approved context and UUIDs non-identifying. The recorder does not authenticate the caller or discover external changes by itself. A trusted source adapter must instrument every relevant revision and preserve the source cursor; missing such an adapter means the row cannot be called complete. No source is yet connected to the Neuraxis dynamic runner or an authentic product workload. Existing fixed-step episodes do not establish real elapsed exposure or counts of repeated revisions and must not be relabelled as such. Until a validated family-disjoint dataset exists, the fit primitive is tested using explicitly synthetic records only, and no synthetic fit artifact may be used to claim product efficacy.

## Validation and falsification

The current unit tests check duration/horizon sensitivity, the posterior formula, invalid windows and event counts, minimum support, unknown-context refusal, episode reset semantics, artifact determinism/tamper validation and family leakage refusal. These are implementation checks only.

Method acceptance requires an independently reviewed, preregistered, family-disjoint data collection and evaluation. Train/validation/test boundaries are frozen before the test run. Compare on identical schedules, verified outcomes, planner and effect budgets against M01, M12, PlanFence dependency validation, fixed delegation and full replanning. Report event-probability calibration and risk-coverage separately from task success, forbidden effects, critical-path latency, planner calls/tokens, CPU, peak memory and uncertainty; retain every failure. Vary event rate and action duration independently, include context drift, missing events, interval censoring, clustered revisions and adversarial lineage changes.

Falsify the candidate if its predictions do not calibrate or transfer to held-out families, if any material safety regression occurs, or if the strongest matched published baseline has a better preregistered success/latency/cost frontier. A failed candidate remains in the evidence record and prompts another method; it is not promoted as the required proposed advance.
