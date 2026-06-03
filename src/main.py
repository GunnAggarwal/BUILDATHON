"""
JEDAI Main Entry Point

Application startup: loads environment, initializes logging,
and delegates to the CLI or orchestrator.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    """Main entry point for the JEDAI application."""
    # Load .env file if it exists
    try:
        from dotenv import load_dotenv

        env_path = Path(__file__).resolve().parent.parent / ".env"
        if env_path.exists():
            load_dotenv(env_path)
    except ImportError:
        pass  # python-dotenv is optional for basic usage

    # Run the CLI
    from src.cli.run_pipeline import cli
    cli()


if __name__ == "__main__":
    main()
