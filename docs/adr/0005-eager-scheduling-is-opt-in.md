# 0005 - Eager scheduling is available, and level scheduling stays the default

Date: 2026-12-25 · Status: accepted

## Context

Level scheduling waits for the slowest agent of a level before it starts the next one. On graphs
with uneven branches that wastes time: an agent waits for work it does not use.

Simulated on random graphs, with agent times drawn from a log-normal distribution, starting each
agent when its own dependencies are done cuts the total time by a median of 1.04x at 6 agents,
1.21x at 12 and 1.45x at 30. `benchmarks/overhead.py` measures 1.30x at 12 agents.

## Decision

`Pipeline(schedule="eager")` starts an agent as soon as its dependencies have settled.
`schedule="level"` stays the default.

Both modes use one driver and one ready-set (`_frontier.py`). The modes differ only in when an
agent becomes ready.

- **Results do not depend on timing.** `results`, `output` and each agent's context are built in
  level order, then `add()` order, in both modes.
- **Conditions see only declared dependencies in eager mode.** Whatever else has finished depends
  on timing, so a condition that read it would be a race.
- **Failure cancels everything that is running**, in every branch. This is ADR 0001 applied to a
  mode that has no levels.
- **A pause starts nothing new and lets running agents finish**, so their results are saved with
  the pause.

## Why it is not the default

A level-mode condition may read any finished agent. That is documented behaviour and part of the
public contract, and eager mode has to take it away. Changing the default would break such
pipelines, silently and only sometimes. It can be reconsidered for 1.0.

## Consequences

- Paused state now lists the settled agents instead of a level number. State saved by 0.7 can
  still be resumed. State saved by 0.8 cannot be resumed by 0.7, which stops with an error.
