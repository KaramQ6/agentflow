# Contributing to agentflowkit

Thank you for your interest in contributing! This guide explains how to work on the project.

## Development Setup

```bash
git clone https://github.com/KaramQ6/agentflow.git
cd agentflow
pip install -e ".[dev]"
```

Verify your setup:

```bash
pytest tests/ -v
```

All tests should pass before you start making changes.

## Project Structure

```
src/agentflow/
├── _frontier.py      # Which agents may start next (pure, no I/O)
├── _scope.py         # Per-run spend and budget reservations
├── agent.py          # @Agent decorator, BaseAgent, the tool loop
├── cache.py          # ResponseCache, InMemoryCache, RedisCache
├── events.py         # EventEmitter for streaming
├── exceptions.py     # Exception hierarchy
├── hitl.py           # ApprovalPolicy, PauseExecution
├── llm.py            # The only module that talks to a provider
├── logging.py        # PipelineLogger (structured JSON)
├── pipeline.py       # Pipeline DAG orchestration (core)
├── rate_limiter.py   # RateLimiter (RPM + concurrency)
├── tools.py          # @tool, schemas from type hints
├── types.py          # Pydantic data models
│                     # Opt-in, not exported from the package root:
├── cli.py            # The agentflowkit command
├── contrib/          # otel, mcp
├── effects.py        # Effect ledgers
├── testing.py        # FakeLLM
├── toolkit.py        # Built-in tools
├── triggers.py       # MQTT
└── templates/        # Data files copied by `agentflowkit new`
```

Changing something in `__all__`? Read [PUBLIC_API.md](PUBLIC_API.md) first. Hard to reverse?
Write an ADR in `docs/adr/`.

## Code Style

We use **ruff** for linting + formatting and **mypy** for type checking.

```bash
ruff check src/ tests/          # Lint
ruff format src/ tests/         # Format
mypy src/agentflow/             # Type check
```

All code must:
- Have full type hints
- Pass `ruff check` with no errors
- Pass `mypy` in strict mode

## Adding a Feature

### New cache backend

1. Subclass `ResponseCache` in `cache.py`
2. Implement `async get(key)` and `async set(key, value, ttl)`
3. Add to `__all__` in `__init__.py`
4. Write tests in `tests/test_cache.py`

### New project template

1. Add `src/agentflow/templates/<name>/` with `app.py`, `demo.py`, `README.md` and
   `tests/test_app.py`. Files shared by all templates are in `_common/`.
2. Add a line to `TEMPLATES` in `cli.py`, to the README and to `docs/guides/cli.md`.
3. `tests/test_cli.py` then creates the project and runs its demo and tests without a network.

### New exception type

1. Add to `exceptions.py` (subclass the appropriate parent)
2. Add to `__all__` in `__init__.py`
3. Import and use in the relevant module

### New pipeline feature

1. Add to `pipeline.py` — keep changes localized to `_PipelineNode`, `Pipeline.add()`, or the execution loop
2. Emit appropriate events for streaming consumers
3. Write tests in `tests/test_parallel.py` or a new test file

## Pull Request Checklist

- [ ] Tests added for new functionality
- [ ] All existing tests still pass (`pytest tests/ -v`)
- [ ] Type hints on all new functions and classes
- [ ] Docstrings on public API additions
- [ ] Entry added to `[Unreleased]` section in `CHANGELOG.md`
- [ ] No new dependencies added without discussion in an issue first

## Commit Message Convention

We use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add Redis cache backend
fix: handle asyncio.TimeoutError in _execute_node
docs: add caching section to README
test: add parallel execution timing test
refactor: extract _resolve_levels from _resolve_order
```

## Running the Full Suite

```bash
pytest tests/ -v --cov=agentflow --cov-report=term-missing
```

Coverage must stay at 90% or more; the run fails below that.

## Releasing

1. Set `version` in `pyproject.toml` and move `[Unreleased]` in `CHANGELOG.md` under it.
2. `python -m build`, then `python scripts/check_sdist.py` and `python scripts/check_wheel.py`.
3. Push a tag `vX.Y.Z`. The publish workflow refuses a tag that does not match the version.
