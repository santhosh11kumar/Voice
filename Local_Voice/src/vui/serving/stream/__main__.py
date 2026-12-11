"""Entry point for: python -m vui.serving.stream <checkpoint_path>"""


"""Entry point for: python -m vui.serving.stream"""

from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[4] / ".env", override=True)

from vui.serving.stream.server import main

main()

