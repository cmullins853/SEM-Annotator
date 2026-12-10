# One local user, with all run state held on the server

FiberSight serves one user from one process bound to `127.0.0.1`. All run state (working set, settings, run status, log, result) lives in a single module-level `STATE` object on the server, not inside any browser page, so every tab shows the same working set and only one run can happen at a time. We took this from the Synplex app, where state held in the page was lost on every refresh, backgrounded tab or reconnect, and a finished run's results were silently dropped (docs/archive/NICEGUI_RESILIENCE_SPEC.md, incident H1).

## Consequences

- Opening a second tab does not give a second, independent workspace. Multi-user or per-tab isolation would mean redesigning state, not adding a feature.
- New UI code must follow the resilience rules in docs/SPEC.md §3: handlers change `STATE` and return, and pages repaint from it.
