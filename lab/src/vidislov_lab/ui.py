"""Look of the page and small parts shared by the tabs."""

import html
from collections.abc import Sequence

import gradio as gr

# For handlers that are quick or show their own progress. One page must not wait for another.
QUICK = {"concurrency_limit": None, "show_progress": "hidden"}

THEME = gr.themes.Default(spacing_size=gr.themes.sizes.spacing_sm)

# Gradio understands only plain rules and @media here, and no commas inside :is() or :has().
CSS = """
/* Status lines */
.states .state {
    font-size: 1rem; font-weight: 600; padding: 0.4rem 0.75rem; border-radius: 0.25rem;
    background: #000; color: #fff; border-left: 0.6rem solid #9e9e9e;
}
.states .listening, .states .ready { border-color: #4caf50; }
.states .transcribing { border-color: #42a5f5; }
.states .loading, .states .starting { border-color: #ffeb3b; }
.states .lagging, .states .problem { background: #ffeb3b; color: #000; border-color: #d50000; }
.live-status .state { font-size: 1.2rem; }
.note { font-size: 0.85rem; color: var(--body-text-color-subdued); }

/* Live: the captions fill the height of the window */
#captions textarea {
    height: calc(100vh - 11rem) !important; min-height: 16rem;
    font-size: clamp(1.4rem, 2.4vw, 2.4rem); line-height: 1.45;
    background: #000; color: #fff; -webkit-text-fill-color: #fff; opacity: 1;
}
@media (max-width: 700px) {
    #captions textarea { height: 50vh !important; }
}

/* Training */
.stage { align-items: center; }
.phrase { font-size: clamp(1.3rem, 2.2vw, 1.9rem); line-height: 1.35; font-weight: 600; }
.cards {
    /* As many columns as fit, but at most three (two gaps, and a little less for rounding) */
    display: grid; gap: 0.75rem; align-items: stretch;
    grid-template-columns: repeat(
        auto-fit, minmax(min(100%, max(17rem, calc((100% - 1.6rem) / 3))), 1fr)
    );
}
.cards > * { min-width: 0 !important; }
.heard { padding: 0.6rem 0.75rem; min-height: 4rem; font-size: 1.1rem; line-height: 1.4; }
.heard b { color: var(--body-text-color-subdued); margin-right: 0.4rem; }
.heard mark { background: #ffe082; color: #000; border-radius: 0.2rem; padding: 0 0.15rem; }
.heard del { color: var(--body-text-color-subdued); }
.grades { padding: 0.4rem !important; }
.grades .wrap:has(> label) { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.3rem; }
.grades label {
    position: relative; justify-content: center; text-align: center;
    padding: 0.5rem 0.25rem; font-size: 0.85rem; line-height: 1.15; white-space: normal;
}
.grades label span { margin: 0 !important; }
.grades label input { position: absolute; opacity: 0; }
.grades label:focus-within { outline: 2px solid var(--color-accent); outline-offset: 1px; }
.grades label.selected { color: #fff; font-weight: 600; }
.grades label.selected:nth-of-type(1) { background: #2e7d32; border-color: #2e7d32; }
.grades label.selected:nth-of-type(2) { background: #a84300; border-color: #a84300; }
.grades label.selected:nth-of-type(3) { background: #b71c1c; border-color: #b71c1c; }
.actions {
    /* Always in reach, also when the cards are longer than the screen */
    position: sticky; bottom: 0; z-index: 10; flex-wrap: nowrap; padding: 0.5rem 0;
    background: var(--body-background-fill);
}
.actions > * { min-width: 0 !important; }
"""


def status_line(state: str, message: str) -> str:
    return f'<div class="state {state}" role="status">{html.escape(message)}</div>'


def heard_text(name: str, parts: Sequence[tuple[str, str]]) -> str:
    """Show what a model heard, with the differences from compare_words() marked."""
    tags = {"same": "{}", "different": "<mark>{}</mark>", "missing": "<del>{}</del>"}
    text = " ".join(tags[kind].format(html.escape(word)) for word, kind in parts)
    return f'<div class="heard"><b>{name}</b>{text or "<i>(heard nothing)</i>"}</div>'
