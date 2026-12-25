# Command line and templates

Installing `agentflowkit` adds a command of the same name. `python -m agentflow` does the same.

## Start a project

```bash
agentflowkit templates
agentflowkit new approval-gate refunds     # template, then folder
cd refunds
python demo.py
```

| Template | Shows |
|---|---|
| `quickstart` | `@Agent`, `depends_on`, `explain()`, cost and time |
| `tool-agent` | `@tool`, built-in tools, an error the model recovers from |
| `research-brief` | fan-out over files, a condition, `budget_usd`, partial results |
| `approval-gate` | `ApprovalPolicy`, `resume()` from another process, the effect ledger |
| `doc-extract` | `output_schema`, a rule that catches wrong totals, many documents at once |
| `iot-monitor` | typed trigger policies, timeouts, `MQTTDaemon` |

Each project has the pipeline in `app.py`, an offline `demo.py`, tests, and a `settings.py`
that reads the model from `.env`. The code is yours: nothing in it is generated again later.

## Run and inspect a pipeline

The target is `module:name`, found from the current folder. The name can be a `Pipeline` or a
function without arguments that returns one. Both commands import the module, so they run its
code: use them only on code you trust.

```bash
agentflowkit explain app:pipe
agentflowkit run app:pipe "Summarize the incident"
cat report.txt | agentflowkit run app:pipe --json > result.json
```

The answer goes to standard output and progress to standard error, so pipes stay clean.

| Exit code | Meaning |
|---|---|
| 0 | done |
| 1 | the run failed |
| 2 | wrong usage, or the target could not be loaded |
| 3 | paused, waiting for approval |
| 4 | stopped by the budget; the partial result is printed |

## Check the installation

`agentflowkit doctor` prints versions, installed extras and which API key variables are set. It
never prints their values. It also finds two problems that are hard to see: another package that
overwrote `agentflow`, and a `PYTHONPATH` that hides your environment.
