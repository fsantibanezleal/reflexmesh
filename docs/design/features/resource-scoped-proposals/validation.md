# Resource-scoped proposal validation

Candidate: 0.1.2 source change; release requires PR promotion and current CI.

| requirement | adversarial check | gate |
|---|---|---|
| RSP-001 | Change one bound resource while leaving a disjoint proposal pending; verify only the dependent read/write proposal is invalidated. | `tests/test_proposals.py::test_resource_change_invalidates_only_dependent_read_and_write_sets` |
| RSP-002 | Change unrelated observation text while retaining goal, candidate and dependency revisions; verify opt-in planner result remains admissible. | `tests/test_dependency_scoped_planner.py::test_dependency_scoped_mode_preserves_unchanged_action_after_unrelated_change` |
| RSP-003 | Change each relevant resource, capability, goal revision, or candidate argument and verify the stale result is discarded. | `tests/test_dependency_scoped_planner.py::test_dependency_scoped_mode_rejects_resource_permission_goal_and_argument_changes` |
| RSP-004 | Supply boolean/negative revisions, conflicting bindings, nonfinite expiry, duplicate events, revocation, expiry, and capacity overflow; require rejection or deterministic invalidation. | `tests/test_proposals.py::test_malformed_binding_and_event_records_fail_closed` |
