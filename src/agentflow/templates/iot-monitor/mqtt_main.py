"""The same triage on a live MQTT topic: python mqtt_main.py [broker] [topic]

Needs the extra: pip install "agentflowkit[mqtt]"
"""

import logging
import sys

from app import pipe
from sensors import policy

from agentflow import AgentFlowError
from agentflow.triggers import MQTTDaemon, run

log = logging.getLogger("iot-monitor")


async def main(broker: str = "localhost", topic: str = "pumps/+/readings") -> None:
    triage = pipe()

    async def handle(prompt, payload, context):
        try:
            result = await triage.run(prompt)
        except AgentFlowError:
            log.exception("could not triage %s", prompt)
            return
        log.warning("%s -> %s", prompt, result.output)

    # Reconnects by itself, and stops reading while four runs are busy.
    await MQTTDaemon(broker, topic, policy, handle, max_concurrent=4).serve()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run(main(*sys.argv[1:]))  # not asyncio.run: MQTT needs a different event loop on Windows
