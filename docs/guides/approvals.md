# Approvals

Some actions need a person. Name the tools, and the run pauses before calling one.

```python
from agentflow import ApprovalPolicy, InMemoryContext, Pipeline

pipe = Pipeline(
    llm=llm,
    memory=InMemoryContext(),      # where the paused run is kept
    approval_policy=ApprovalPolicy(blocked_tools=["issue_refund"]),
)
pipe.add(support)

result = await pipe.run("Order A-100 arrived damaged, please refund it")
if result.status == "paused":
    info = result.pause_info       # agent_name, tool_name, tool_arguments, session_id
    result = await pipe.resume(info["session_id"], "ok by Lina", approved=True)
```

With `approved=False` the tool is not called, and the model receives your message as the answer.

- `allowed_tools=[...]` reverses the rule: everything else needs approval. A `custom_rule` can
  look at the arguments, for example to approve small amounts automatically.
- Each guarded call needs its own decision. A run can pause again after you resume it, so check
  `status` every time. A rejection also drops the other calls of the same reply.
- An approved call that started but left no result, after a crash for example, is not repeated:
  `resume()` raises `EffectUncertainError`. Check what happened, then call it again with
  `on_in_doubt="retry"` or `"skip"`.
- Agents that run beside the paused one finish first, and their results are kept.
- A tool that needs approval is refused inside a supervisor's workers, because a worker cannot
  pause the run. Give it to an agent in the pipeline.

## Approving later, or from another process

`InMemoryContext` disappears with the process. Use `RedisContext`, or copy the small
`FileMemory` class from the template:

```bash
agentflowkit new approval-gate
```

A saved run contains the whole conversation, so protect it like the data in it. Anyone who can
change it can change what is approved.

Two people may press Approve together. One `Pipeline` object accepts only the first. With
several processes, also use a shared [effect ledger](effects.md), so the action itself cannot
run twice.
