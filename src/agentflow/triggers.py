"""Event-driven triggers for autonomous pipeline execution.

Two ways to drive a pipeline from a live data stream:

- :class:`BaseTrigger` / :class:`MQTTTrigger` yield
  ``(task_prompt, context_data)`` tuples that :meth:`agentflow.Pipeline.serve`
  consumes — the pipeline owns the run loop.
- :class:`MQTTDaemon` owns its own loop (with reconnection backoff) and filters
  payloads through a :class:`TriggerPolicy` before invoking your handler — use
  it when you need payload validation or you are not driving a ``Pipeline``.

This module is opt-in: it is not re-exported from the top-level package and is
excluded from the stability contract (see PUBLIC_API.md).
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable, Coroutine
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

try:
    import aiomqtt  # noqa: F401
except ImportError:  # pragma: no cover
    aiomqtt = None  # type: ignore[assignment,unused-ignore]

_logger = logging.getLogger(__name__)

T = TypeVar("T")


def run(main: Coroutine[Any, Any, T]) -> T:
    """``asyncio.run`` for programs that use MQTT.

    The MQTT client needs ``loop.add_reader``, which the default Windows loop does not
    have. That other loop cannot start subprocesses, so on Windows do not combine MQTT
    with ``SubprocessSandbox`` in one process. Elsewhere this is plain ``asyncio.run``.
    """
    if sys.platform != "win32":
        return asyncio.run(main)
    if sys.version_info >= (3, 11):
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            return runner.run(main)
    loop = asyncio.SelectorEventLoop()
    try:
        return loop.run_until_complete(main)
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


def _require_selector_loop() -> None:
    """Fail with the fix, instead of reconnecting forever on a loop that cannot work."""
    proactor = getattr(asyncio, "ProactorEventLoop", None)
    if proactor is not None and isinstance(asyncio.get_running_loop(), proactor):
        raise RuntimeError(
            "MQTT does not work on the default Windows event loop. Start the program with "
            "agentflow.triggers.run(main()) instead of asyncio.run(main())."
        )


class BaseTrigger(ABC):
    """Abstract base for event-driven triggers.

    Subclasses implement :meth:`listen` to connect to a data source and yield
    ``(task_prompt, context_data)`` tuples.  Each yielded tuple spawns one
    pipeline run via :meth:`Pipeline.serve`.

    Usage::

        class MyTrigger(BaseTrigger):
            async def listen(self) -> AsyncGenerator[tuple[str, dict[str, Any]], None]:
                while True:
                    data = await some_source.receive()
                    yield f"Process: {data}", {"raw": data}
    """

    @abstractmethod
    async def listen(self) -> AsyncGenerator[tuple[str, dict[str, Any]], None]:
        """Yield ``(task_prompt, context_data)`` tuples indefinitely.

        Each tuple describes a self-contained pipeline invocation:
        ``task_prompt`` is the string passed as the pipeline task and
        ``context_data`` is an arbitrary dict available to agents via
        the execution context.
        """
        if False:  # pragma: no cover
            yield


class MQTTTrigger(BaseTrigger):
    """Trigger that subscribes to an MQTT topic and yields sensor/data payloads.

    Requires the optional ``mqtt`` extra: ``pip install agentflowkit[mqtt]``.

    Args:
        broker: MQTT broker hostname or IP (e.g. ``"localhost"``).
        port: Broker port (default 1883). Use 8883 for TLS typically.
        topic: MQTT topic filter to subscribe to (supports wildcards ``+``, ``#``).
        prompt_template: Python format string used to build the task prompt.
            The incoming JSON payload is available as ``{data}``.  Example:
            ``"Analyze this sensor anomaly: {data}"``.
        username: Optional broker username.
        password: Optional broker password.

    Example::

        trigger = MQTTTrigger(
            broker="192.168.1.100",
            topic="factory/+/sensors",
            prompt_template="Robot arm anomaly detected: {data}",
        )
        async for prompt, ctx in trigger.listen():
            print(prompt, ctx)
    """

    def __init__(
        self,
        broker: str,
        topic: str = "#",
        port: int = 1883,
        prompt_template: str = "Analyze this data: {data}",
        username: str | None = None,
        password: str | None = None,
    ):
        self._broker = broker
        self._port = port
        self._topic = topic
        self._prompt_template = prompt_template
        self._username = username
        self._password = password

    async def listen(self) -> AsyncGenerator[tuple[str, dict[str, Any]], None]:
        """Connect to broker, subscribe to topic, and yield incoming payloads."""
        if aiomqtt is None:
            raise ImportError(
                "aiomqtt is required for MQTTTrigger.  Install with: "
                "pip install agentflowkit[mqtt]"
            )

        _require_selector_loop()
        async with aiomqtt.Client(
            hostname=self._broker,
            port=self._port,
            username=self._username,
            password=self._password,
        ) as client:
            await client.subscribe(self._topic)
            async for message in client.messages:
                try:
                    payload_str = message.payload.decode("utf-8")
                except UnicodeDecodeError:
                    payload_str = message.payload.decode("utf-8", errors="replace")

                ctx: dict[str, Any] = {
                    "topic": message.topic.value,
                    "qos": int(message.qos),
                    "payload_raw": payload_str,
                }

                # Attempt JSON parse; fall back to raw string on failure.
                try:
                    parsed = json.loads(payload_str)
                    ctx["payload"] = parsed
                except (ValueError, TypeError):
                    ctx["payload"] = payload_str  # non-JSON payload → raw string

                task_prompt = self._prompt_template.format(data=payload_str)
                yield task_prompt, ctx


class _LenientFields(dict[str, Any]):
    """Format map that leaves an unknown placeholder in place instead of raising."""

    def __missing__(self, key: str) -> str:
        _logger.warning("Trigger prompt template references unknown field %r", key)
        return "{" + key + "}"


class TriggerPolicy(ABC):
    """Abstract base for trigger policies that evaluate payload conditions.

    Subclasses implement :meth:`evaluate` to inspect an incoming payload and
    decide whether a pipeline should be spawned.
    """

    @abstractmethod
    def evaluate(self, payload: dict[str, Any]) -> bool:
        """Return True if the payload should trigger a pipeline run."""

    @abstractmethod
    def build_task_prompt(self, payload: dict[str, Any]) -> str:
        """Build the task prompt string from the validated payload."""


class PydanticTriggerPolicy(TriggerPolicy):
    """Trigger policy that validates payloads with a Pydantic model and evaluates
    a user-supplied condition.

    Args:
        model: A Pydantic ``BaseModel`` subclass used to validate incoming
               JSON payloads.  Invalid payloads are rejected silently.
        condition: A callable receiving the validated model instance; returns
                   ``True`` when a pipeline should be triggered.
        prompt_template: Python format string for building the task prompt.
                         The validated model fields are available as format
                         variables (e.g. ``"battery: {battery}% at {altitude}m"``).

    Example::

        class DroneTelemetry(BaseModel):
            battery: float
            altitude: float
            altitude_drop_rate: float

        def low_battery_or_rapid_descent(data: DroneTelemetry) -> bool:
            return data.battery < 15 or data.altitude_drop_rate > 5

        policy = PydanticTriggerPolicy(
            model=DroneTelemetry,
            condition=low_battery_or_rapid_descent,
            prompt_template="Drone alert: battery={battery}%, altitude={altitude}m",
        )
    """

    def __init__(
        self,
        model: type[BaseModel],
        condition: Callable[[Any], bool],
        prompt_template: str = "Analyze this data: {data}",
    ):
        self._model = model
        self._condition = condition
        self._prompt_template = prompt_template

    def evaluate(self, payload: dict[str, Any]) -> bool:
        try:
            validated = self._model(**payload)
        except ValidationError:
            _logger.debug("Payload failed Pydantic validation: %s", payload)
            return False
        return self._condition(validated)

    def build_task_prompt(self, payload: dict[str, Any]) -> str:
        """Render the prompt template against the validated payload.

        ``{data}`` is always the raw JSON payload and wins over a model field
        of the same name. Placeholders naming a field that does not exist are
        left in the prompt verbatim and logged, rather than raising: this runs
        inside a daemon processing live messages, where a template typo must
        not take down the listener.
        """
        try:
            fields: dict[str, Any] = self._model(**payload).model_dump()
        except ValidationError:
            fields = payload
        return self._prompt_template.format_map(
            _LenientFields(fields, data=json.dumps(payload))
        )


class MQTTDaemon:
    """Standalone MQTT event-driven daemon with exponential backoff reconnection.

    Subscribes to an MQTT topic, validates incoming JSON payloads against
    a :class:`TriggerPolicy`, and spawns a user-supplied async handler
    via ``asyncio.create_task`` — never blocking the MQTT listener loop.

    Connection drops are handled with exponential backoff (base delay with
    jitter) up to a configurable maximum delay.

    Requires the ``mqtt`` extra: ``pip install agentflowkit[mqtt]``

    Args:
        broker: MQTT broker hostname or IP.
        topic: MQTT topic filter to subscribe to.
        policy: A :class:`TriggerPolicy` for payload validation and condition
                evaluation.
        handler: Async callable ``(task_prompt, payload, context) -> None``
                 invoked in a background task when the policy triggers.
        port: Broker port (default 1883).
        username: Optional broker username.
        password: Optional broker password.
        backoff_base: Base delay in seconds for exponential backoff (default 1.0).
        backoff_max: Maximum backoff delay in seconds (default 60.0).
        backoff_jitter: Add random jitter up to this many seconds (default 0.5).
        max_concurrent: Handlers allowed in flight at once; the listener stops
            reading messages while they are all busy. ``None`` (default) is unlimited.

    Example::

        daemon = MQTTDaemon(
            broker="localhost",
            topic="drones/+/telemetry",
            policy=my_policy,
            handler=my_handler,
        )
        await daemon.serve()
    """

    def __init__(
        self,
        broker: str,
        topic: str,
        policy: TriggerPolicy,
        handler: Callable[[str, dict[str, Any], dict[str, Any]], Any],
        port: int = 1883,
        username: str | None = None,
        password: str | None = None,
        backoff_base: float = 1.0,
        backoff_max: float = 60.0,
        backoff_jitter: float = 0.5,
        max_concurrent: int | None = None,
    ):
        if max_concurrent is not None and max_concurrent < 1:
            raise ValueError(f"max_concurrent must be at least 1, got {max_concurrent}")
        self._slots = asyncio.Semaphore(max_concurrent) if max_concurrent is not None else None
        self._broker = broker
        self._port = port
        self._topic = topic
        self._policy = policy
        self._handler = handler
        self._username = username
        self._password = password
        self._backoff_base = backoff_base
        self._backoff_max = backoff_max
        self._backoff_jitter = backoff_jitter
        # Strong references to in-flight handler tasks; asyncio only keeps
        # weak references, so unanchored tasks can be garbage-collected mid-run.
        self._handler_tasks: set[asyncio.Task[Any]] = set()

    def _task_prompt(self, payload: Any, topic: str) -> str | None:
        """The prompt for *payload*, or None if it should not trigger.

        Anyone who can publish to the topic chooses the payload, so nothing in it may
        reach the reconnect handler: one retained bad message would loop forever.
        """
        if not isinstance(payload, dict):
            _logger.debug("MQTT payload on %s is not a JSON object", topic)
            return None
        try:
            return self._policy.build_task_prompt(payload) if self._policy.evaluate(payload) else None
        except Exception:
            _logger.exception("Trigger policy failed on a message from %s; skipping it", topic)
            return None

    async def _dispatch(
        self, task_prompt: str, payload: dict[str, Any], ctx: dict[str, Any]
    ) -> None:
        """Run the handler in the background, waiting for a free slot first."""
        if self._slots is not None:
            await self._slots.acquire()
        task = asyncio.create_task(self._handler(task_prompt, payload, ctx))
        self._handler_tasks.add(task)
        task.add_done_callback(self._handler_done)

    def _handler_done(self, task: asyncio.Task[Any]) -> None:
        self._handler_tasks.discard(task)
        if self._slots is not None:
            self._slots.release()
        if not task.cancelled() and (error := task.exception()) is not None:
            _logger.error("MQTT handler failed: %s", error, exc_info=error)

    async def _backoff(self, delay: float) -> float:
        """Wait *delay* seconds (plus jitter) and return the next delay."""
        jitter = time.monotonic() % 1 * self._backoff_jitter
        await asyncio.sleep(delay + jitter)
        return min(delay * 2, self._backoff_max)

    async def serve(self) -> None:
        """Run the MQTT daemon forever with automatic reconnection.

        Spawns ``asyncio.create_task`` for each triggered pipeline so the
        MQTT listener is never blocked.
        """
        if aiomqtt is None:
            raise ImportError(
                "aiomqtt is required for MQTTDaemon.  Install with: "
                "pip install agentflowkit[mqtt]"
            )
        _require_selector_loop()

        delay = self._backoff_base

        while True:
            try:
                async with aiomqtt.Client(
                    hostname=self._broker,
                    port=self._port,
                    username=self._username,
                    password=self._password,
                ) as client:
                    await client.subscribe(self._topic)
                    _logger.info(
                        "MQTT daemon connected to %s:%d [%s]",
                        self._broker,
                        self._port,
                        self._topic,
                    )
                    delay = self._backoff_base  # reset backoff on success

                    async for message in client.messages:
                        try:
                            payload_str = message.payload.decode("utf-8")
                        except UnicodeDecodeError:
                            payload_str = message.payload.decode("utf-8", errors="replace")

                        try:
                            parsed = json.loads(payload_str)
                        except (json.JSONDecodeError, TypeError):
                            _logger.debug("Non-JSON MQTT payload on %s", message.topic.value)
                            continue

                        ctx: dict[str, Any] = {
                            "topic": message.topic.value,
                            "qos": int(message.qos),
                        }

                        task_prompt = self._task_prompt(parsed, message.topic.value)
                        if task_prompt is not None:
                            await self._dispatch(task_prompt, parsed, ctx)

            except asyncio.CancelledError:
                _logger.info("MQTT daemon cancelled")
                raise

            except Exception as exc:
                _logger.warning(
                    "MQTT daemon connection lost (%s). "
                    "Reconnecting in %.1fs...",
                    exc,
                    delay,
                )
                delay = await self._backoff(delay)

            else:
                # The stream ended without raising — the broker closed the
                # subscription cleanly. Reconnecting straight away would spin
                # this loop with no suspension point and starve the event loop,
                # so a clean end backs off exactly like a dropped connection.
                _logger.warning(
                    "MQTT message stream ended. Reconnecting in %.1fs...", delay
                )
                delay = await self._backoff(delay)
