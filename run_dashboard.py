#!/usr/bin/env python
"""Run the command deck dashboard."""
from command_deck import run_web_dashboard
import asyncio

if __name__ == "__main__":
    asyncio.run(run_web_dashboard(8081))