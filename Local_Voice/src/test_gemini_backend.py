
import asyncio
import os

from dotenv import load_dotenv
from vui.serving.stream.llm_backend import GeminiBackend

load_dotenv()


async def main():
    backend = GeminiBackend(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    )

    messages = [
        {"role": "system", "content": "You are a helpful voice assistant."},
        {"role": "user", "content": "Explain what a load balancer is in two sentences."},
    ]

    print("\n--- COMPLETE TEST ---")
    result = await backend.complete(messages)
    print(result)

    print("\n--- STREAM TEST ---")
    async for chunk in backend.stream(messages):
        print(chunk, end="", flush=True)

    print("\n\nBoth tests finished.")

    await backend.client.aio.aclose()


if __name__ == "__main__":
    asyncio.run(main())
