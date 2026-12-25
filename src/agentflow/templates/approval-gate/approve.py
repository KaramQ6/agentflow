"""Decide on a paused run: python approve.py SESSION yes|no [reason]"""

import asyncio
import sys

from app import pipe


async def main(session_id: str, answer: str, *reason: str) -> None:
    result = await pipe().resume(session_id, " ".join(reason), approved=answer == "yes")
    if result.status == "paused":
        info = result.pause_info
        print(f"Paused again: {info['tool_name']}({info['tool_arguments']}), session {info['session_id']}")
    else:
        print(result.output)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[2] not in ("yes", "no"):
        sys.exit(__doc__)
    asyncio.run(main(*sys.argv[1:]))
