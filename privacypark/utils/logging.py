"""Logging utilities for privacypark."""

import logging


def configure_logging(level=logging.INFO):
    """Configure logging with rich handler."""
    from rich.logging import RichHandler

    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=False, markup=True, tracebacks_word_wrap=False, enable_link_path=False)],
    )


def configure_ray_logging(level=logging.INFO):
    """Configure ray logging with rich handler."""
    from rich.logging import RichHandler

    log_ray = logging.getLogger("ray")
    log_ray.setLevel(level)

    # Remove all existing handlers
    for handler in log_ray.handlers[:]:
        log_ray.removeHandler(handler)

    # Create and configure the handler before adding it
    rich_handler = RichHandler(rich_tracebacks=False, markup=True, tracebacks_word_wrap=False, enable_link_path=False)
    rich_handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))

    # Add the configured handler
    log_ray.addHandler(rich_handler)
