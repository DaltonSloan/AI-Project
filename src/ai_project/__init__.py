"""
AI-assisted electrical diagram interpreter.

This package provides reusable modules for ingesting diagram assets,
detecting components, tracing wiring, and exporting structured graph data.
"""

from importlib.metadata import version, PackageNotFoundError


def get_version() -> str:
    """Return the installed package version or '0.0.0-dev' if unavailable."""
    try:
        return version("ai_project")
    except PackageNotFoundError:
        return "0.0.0-dev"


__all__ = ["get_version"]
