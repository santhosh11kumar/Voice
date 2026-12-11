
import asyncio
import os

from dotenv import load_dotenv
from vui.serving.stream.llm_backend import GeminiBackend
from vui.serving.stream import tools as tools_registry

load_dotenv()


async def main():
    tools_registry.load_tools()

    backend = GeminiBackend(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    )

    messages = [
        {
            "role": "system",
            "content": """
            You are a tool selection assistant.
            The user wants to set a timer.
            You MUST call the set_timer function.
            Use 10 seconds and subject 'testing'.
            Do not answer with normal text.
            """
        },
        {
            "role": "user",
            "content": "Set a timer for 10 seconds."
        }
    ]

    try:
        result = await backend.complete(
            messages,
            tools=tools_registry.tools_list(),
            temperature=0.0,
        )

        print("\n--- GEMINI FUNCTION CALL TEST ---")
        print(result)

        tool_calls = result.get("tool_calls") or []

        if not tool_calls:
            print("\nFAILED: Gemini did not return a function call.")
            return

        function = tool_calls[0]["function"]

        print("\n--- VALIDATION ---")
        print("Function:", function["name"])
        print("Arguments:", function["arguments"])
        print("Arguments type:", type(function["arguments"]))

        assert function["name"] == "set_timer"
        assert isinstance(function["arguments"], dict)
        assert function["arguments"]["seconds"] == 10

        print("\nSUCCESS: Gemini returned the expected function call.")

    finally:
        await backend.client.aio.aclose()


if __name__ == "__main__":
    asyncio.run(main())
