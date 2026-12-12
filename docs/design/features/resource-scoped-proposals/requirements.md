# Resource-scoped proposal invalidation requirements

Date: 2026-12-12. New implementation on the current release line.

```text
R-016 WHEN a proposal binds resource read/write revisions, THE proposal index SHALL invalidate it when a bound revision changes and preserve proposals with disjoint bindings.
Gate: tests/test_proposals.py::test_resource_change_invalidates_only_dependent_read_and_write_sets
R-017 WHEN a planner returns a one-step action, THE opt-in dependency-scoped deliberator SHALL preserve it across unrelated observation changes only when goal revision, exact candidate contract, bound resource versions, and required capability versions remain current.
Gate: tests/test_dependency_scoped_planner.py::test_dependency_scoped_mode_preserves_unchanged_action_after_unrelated_change
R-018 WHEN a capability is revoked, an action candidate changes, or an explicit dependency revision changes, THE deliberator SHALL discard the pending proposal.
Gate: tests/test_dependency_scoped_planner.py::test_dependency_scoped_mode_rejects_resource_permission_goal_and_argument_changes
R-019 WHEN revisions, expiry, duplicate events, capacity, or proposal identities are malformed or stale, THE index SHALL fail closed and SHALL NOT grant effect authority.
Gate: tests/test_proposals.py::test_malformed_binding_and_event_records_fail_closed
```
