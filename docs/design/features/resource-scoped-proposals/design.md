# Resource-scoped proposal invalidation design

## Decision

Add a bounded in-memory `ProposalIndex` and an opt-in `AsyncDeliberator(dependency_scoped=True)` path. The default remains the existing strict whole-observation binding. The opt-in path applies only to a single returned action, not a multi-step planner plan.

The candidate action must be identical at submission and poll time, including tool, arguments, authority requirements, and declared resource revisions. `Observation.state` must expose an unchanged monotonic integer `goal_revision` and a `capability_versions` mapping containing monotonic integer revisions for every required capability. Candidate resource revisions bind the proposal conservatively as both read and write dependencies because the current `Candidate` contract does not distinguish those sets. Missing or malformed bindings, wait/stop responses after any observation change, changed candidate data, or changed relevant revisions discard the result. The effect broker independently validates every action at dispatch.

`ProposalIndex` handles the coordination primitive directly: it supports explicit read/write and capability revision sets, deterministic invalidation results, bounded duplicate-event memory, finite proposal capacity, monotonic expiry, and thread-safe registration/invalidation. Its memory is process-local. The application must drop pending proposals after restart.

## Alternatives considered

| Alternative | Decision |
|---|---|
| Invalidate every proposal on any observation revision | Safe baseline and retained by default, but cannot preserve work with disjoint resource dependencies. |
| Accept a planner result whenever its action ID still exists | Rejected: the same ID can refer to changed arguments, resources, or permissions. |
| Infer dependencies from goal prose or model explanation | Rejected: text does not bind concrete revisions and cannot establish authority. |
| Use a distributed CRDT or persistent graph database | Deferred: this local coordinator does not yet establish multi-host consistency; it adds storage/coordination cost without evidence of need. |
| Use Rust for the in-memory index | Rejected for this pass: the critical section is small Python coordination metadata; no measured bottleneck justifies native FFI complexity. The existing Rust broker remains the authority gate. |

## Limits

The primitive does not infer a plan's semantic dependency graph, undo effects, prove proposal quality, provide durable pending-plan recovery, or create hard real-time guarantees. The opt-in deliberator preserves one unchanged action across an unrelated observation update; it does not claim to preserve arbitrary multi-step plans. System-level utility requires the preregistered Neuraxis dynamic-control evaluation.

## M12 integration

M12 exposes `dependency_scoped_invalidation=False` as an explicit opt-in. The legacy path retains its whole-observation binding and bounded deliberation hold. The opt-in path routes requests through `AsyncDeliberator(dependency_scoped=True)`, polls without waiting, and continues the recurrent fast policy while the planner is pending. A completed action can replace that fast result only after the deliberator validates the goal revision, exact candidate, resource versions, and required capability versions. Missing or changed bindings lead to a fast-policy fallback. Proposal outcomes are collected at episode completion; broker admission remains mandatory. This integration changes runtime behavior but is not evidence of improved task success or resource use.
