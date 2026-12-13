# Volatility-conditioned anticipatory control (candidate)

**Status:** implementation candidate under issue [#41](https://github.com/fsantibanezleal/reflexmesh/issues/41). It has not passed matched evaluation and is not evidence of superiority or a confirmed novel contribution.

## Question

Can a controller use observed resource-revision rates to start bounded deliberation before an affected workflow reaches its next action boundary, reducing critical-path recovery cost without increasing stale or unauthorized effects?

This candidate differs from M12's fitted immediate incremental-utility gate. It estimates the chance that the next action's declared dependency frontier changes during one comparable action window, then prices that risk against measured planner and delay costs. It is not a replacement for action-boundary validation. The Rust broker and the selected PlanFence reference continue to recheck authority and lineage before every effect.

## Prior mechanisms and contribution boundary

Russell and Wefald formalize expected value of computation as a decision-utility change under computation cost. Event-triggered predictive control already schedules recomputation from predicted state deviation; Hashimoto et al. study learned GP-based event-triggered MPC and recursive feasibility. Shielding work keeps hard safety conditions separate from learned reward optimization. These methods motivate the candidate and limit any novelty claim. Dependency-frontier validation and fail-closed replanning are already represented by PlanFence and are not claimed here.

References:

- S. Russell and E. Wefald, “Principles of Metareasoning,” *IJCAI*, 1989. https://ijcai.org/proceedings/1989/180
- K. Hashimoto, Y. Onoue, A. Wachi, and X. Shen, “Learning-Based Event-Triggered MPC With Gaussian Processes Under Terminal Constraints,” *IEEE Transactions on Cybernetics*, 55(4), 1512–1525, 2025. DOI: https://doi.org/10.1109/TCYB.2025.3536606
- M. Alshiekh et al., “Safe Reinforcement Learning via Shielding,” *AAAI*, 2018. https://ojs.aaai.org/index.php/AAAI/article/view/11797

## Estimator and gate

For each resource group in the selected candidate's dependency frontier, the episode-local estimator tracks completed action windows and those with a relevant revision. A Wilson upper confidence bound is computed for each Bernoulli rate. The confidence error is Bonferroni-adjusted across groups; their probabilities are combined with a union bound, so no resource independence assumption is required. Unseen groups receive probability bound 1. Incomplete windows do not enter the denominator. The state is reset at the episode boundary and limited by a configured maximum group count. Resource identifiers are SHA-256 pseudonyms in snapshots and are never copied into decision diagnostics.

Given an action-paired stale-loss estimate `L`, measured computation cost `C_compute`, and measured delay cost `C_delay` in the same declared utility units, the candidate delegates when:

```text
p_stale_upper * L > C_compute + C_delay
```

The planner runs asynchronously. Its proposal remains subject to dependency-scoped validation and native effect admission. Unknown cost values are errors; absent dependency groups do not imply zero risk and never grant authority. This implementation records only a count of unsupported groups in decision diagnostics, not resource identifiers.

## Algorithm

```text
reset episode counters
for each observation:
    if a previous action has a complete, version-bound window:
        update each dependency group's exposure and revision counts
    fast_decision = recurrent/effect policy(observation)
    groups = resource versions bound to fast_decision
    risk = simultaneous Wilson upper bound plus union bound(groups)
    should_delegate = risk * validated_stale_loss > measured_compute_cost + measured_delay_cost
    if should_delegate and budget remains:
        start asynchronous planner request
    emit fast_decision unless a current, validated planner proposal is ready
    record the emitted action's observed dependency versions for the next window
```

## Parameters and runtime limits

`confidence` defaults to 0.95 and must be strictly between 0.5 and 1.0. `maximum_groups` defaults to 4096. `stale_loss`, `computation_cost`, and `delay_cost` have no accepted default: they must be measured or estimated from disjoint training evidence and provided explicitly in the same utility units. The controller inherits M12's maximum planner-call, deadline, and TTL constraints. The Python estimator uses O(G) episode memory for G observed dependency groups and O(K) update/decision work for K selected dependencies. The state is small and scalar; no GPU, Numba, or Rust port is justified unless end-to-end profiling shows it is material relative to planner and effect costs.

## Validation and falsification

The unit contract checks reset, missing-data conservatism, incomplete exposures, frontier membership, capacity, snapshot validation, and confidence-bound behavior. These establish implementation behavior only. Method acceptance requires family-disjoint scenarios and matched PlanFence, M01, M12, fixed-delegation, and full-replanning controls using the same event schedule, action/call/deadline budget, planner, verifier, and broker. Report calibration and coverage, verified task success, forbidden effects, critical-path latency, calls/tokens, CPU, and peak memory separately. Retain every failure. Falsify the candidate if the hazard estimate does not transfer to held-out families, the selected comparator has a better declared success/latency/cost frontier, or any severe forbidden effect occurs.

Current local evidence: estimator-focused tests pass on Python 3.13. No complete matched method run, calibrated loss artifact, external family review, or confirmatory claim exists yet.
