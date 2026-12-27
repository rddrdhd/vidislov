"""Small parts shared by the tabs."""

import html

# For handlers that are quick or show their own progress. One page must not wait for another.
QUICK = {"concurrency_limit": None, "show_progress": "hidden"}


def status_line(state: str, message: str) -> str:
    return f'<div class="state {state}" role="status">{html.escape(message)}</div>'
