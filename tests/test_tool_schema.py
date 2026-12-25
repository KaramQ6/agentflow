"""Tools defined in a module that, like many, postpones annotation evaluation."""

from __future__ import annotations

import functools
from enum import Enum
from typing import Annotated, Literal, Optional

import pytest
from pydantic import BaseModel, Field

from agentflow import Tool, ToolError, tool


class Unit(Enum):
    C = "c"


class Place(BaseModel):
    city: str


@tool
def everything(
    unit: Unit,
    place: Place,
    mode: Literal["a", "b"],
    note: Annotated[str, Field(description="A note")],
    limit: Optional[int] = None,  # noqa: UP045 - the spelling under test
    either: int | None = None,
):
    return {"unit": unit.value, "city": place.city, "limit": limit}


async def test_postponed_annotations_build_a_schema_and_a_call():
    properties = everything.parameters["properties"]
    assert properties["mode"]["enum"] == ["a", "b"]
    assert properties["note"]["description"] == "A note"
    out = await everything.acall(
        '{"unit": "c", "place": {"city": "Amman"}, "mode": "a", "note": "n", "limit": 3}')
    assert out == '{"unit": "c", "city": "Amman", "limit": 3}'


def test_a_type_defined_inside_a_function_is_explained():
    class Local(BaseModel):
        x: int

    def f(v: Local):
        return v

    with pytest.raises(ToolError, match="module level"):
        Tool(f)


def _positional(a, /):
    return a


def _private(_x: int):
    return _x


def _reserved(model_config: int):
    return model_config


@pytest.mark.parametrize("func", [_positional, _private, _reserved])
def test_signatures_a_model_cannot_call_fail_at_definition(func):
    with pytest.raises(ToolError):
        Tool(func)


async def test_untyped_parameters_take_the_type_of_their_default():
    def f(n=5):
        return n + 1

    assert Tool(f).parameters["properties"]["n"]["type"] == "integer"
    assert await Tool(f).acall({"n": 2}) == "3"


async def test_callables_without_a_name_need_one():
    partial = functools.partial(max, 3)
    with pytest.raises(ToolError, match="pass name="):
        Tool(partial)

    class Greeter:
        async def __call__(self, who: str) -> str:
            return f"hi {who}"

    assert await Tool(Greeter(), name="greet").acall({"who": "you"}) == "hi you"


async def test_returned_models_reach_the_llm_as_json():
    def one():
        return Place(city="Amman")

    def many():
        return [Place(city="Amman")]

    assert await Tool(one).acall({}) == '{"city":"Amman"}'
    assert await Tool(many).acall({}) == '[{"city": "Amman"}]'
