# Serving

## Over HTTP, with live progress

`pipe.stream()` yields events while the run is going on. This sends them as server-sent events
with FastAPI, which is not a dependency of agentflow:

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()

@app.get("/runs")
async def run(task: str):
    async def events():
        async for event in pipe.stream(task):
            yield f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
```

Each agent is reported when it finishes, not when its level does. The last event is
`pipeline_complete` with the full `output`, `pipeline_paused`, or `pipeline_error`. After a budget
stop, `pipeline_error` also carries `spent_usd` and `partial_result`. One `Pipeline` can serve
many requests at once.

Put your own authentication and a `budget_usd` in front of anything public: every request spends
your money.

## From a sensor or a queue

```bash
agentflowkit new iot-monitor
pip install "agentflowkit[mqtt]"
```

```python
from agentflow.triggers import MQTTDaemon, PydanticTriggerPolicy, run_mqtt

policy = PydanticTriggerPolicy(Reading, lambda r: r.temperature_c > 80, "Pump {pump} is hot")

async def handle(prompt, payload, context):
    print((await pipe.run(prompt)).output)

run_mqtt(MQTTDaemon("localhost", "pumps/+/readings", policy, handle, max_concurrent=4).serve())
```

The policy is plain code, so normal readings never reach a model. The daemon reconnects by
itself and skips messages it cannot read. An alarm that lasts runs the handler once, then at most
every `cooldown_s` (30) seconds. While `max_concurrent` handlers are busy a new alarm is skipped,
and fires again on the next message.

Start it with `run_mqtt`, not `asyncio.run`: on Windows the MQTT library needs a
different event loop.

For another source, write a `BaseTrigger` whose `listen()` yields `(task, context)` pairs, and pass
it to `pipe.serve(trigger, max_concurrent=4)`. Up to `max_pending` (100) tasks wait, and then the
trigger does. When a fresh reading is worth more than a late one, drop the old ones instead:

```python
await pipe.serve(trigger, max_concurrent=2, overflow="drop_oldest", max_age_s=30)
```
