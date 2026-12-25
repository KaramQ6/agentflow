"""The reading format, the rule for what deserves an agent's attention, and a recorded stream."""

from pydantic import BaseModel

from agentflow.triggers import PydanticTriggerPolicy


class Reading(BaseModel):
    pump: str
    temperature_c: float
    vibration_mm_s: float


def is_abnormal(reading: Reading) -> bool:
    return reading.temperature_c > 80 or reading.vibration_mm_s > 7.1


# Plain code filters the stream, so normal readings cost nothing.
policy = PydanticTriggerPolicy(
    Reading,
    is_abnormal,
    "Pump {pump}: {temperature_c} C, vibration {vibration_mm_s} mm/s",
)

RECORDED = [
    {"pump": "P1", "temperature_c": 61.0, "vibration_mm_s": 2.0},
    {"pump": "P2", "temperature_c": 64.5, "vibration_mm_s": 9.8},
    {"pump": "P3", "temperature_c": "sensor offline"},
    {"pump": "P1", "temperature_c": 62.0, "vibration_mm_s": 2.1},
    {"pump": "P4", "temperature_c": 93.0, "vibration_mm_s": 3.0},
]
