"""The lab web page. Start it with scripts/lab.ps1."""

import html
import os
import tempfile
import threading
import time
from pathlib import Path

# Gradio reads this when it is imported.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr
from dotenv import load_dotenv
from gradio.processing_utils import audio_from_file

from vidislov_lab.compare import Comparison
from vidislov_lab.live import LiveService
from vidislov_lab.models import (
    ModelInfo,
    SharedModels,
    find_model,
    label,
    load_model,
    read_models,
)
from vidislov_lab.storage import Storage
from vidislov_lab.training_tab import build_training_tab
from vidislov_lab.ui import CSS, QUICK, THEME, status_line

DEFAULT_MODEL = "whisper-small"
CHUNK_S = 0.25  # how often the browser sends audio
REFRESH_S = 0.5  # how often the page asks for new text
STOP_GRACE_S = 0.5  # time for audio already on its way to arrive after stop


def build_page(
    live: LiveService, models: dict[str, ModelInfo], storage: Storage, comparison: Comparison
) -> gr.Blocks:
    def choices() -> list[tuple[str, str]]:
        return [(label(model), model.id) for model in models.values()]

    def on_audio(path: str | None, request: gr.Request) -> None:
        if path is None:
            return
        try:
            sample_rate, samples = audio_from_file(path)
        finally:
            Path(path).unlink(missing_ok=True)  # do not leave recordings behind
        live.session(request.session_hash).feed(sample_rate, samples)

    def on_start(request: gr.Request) -> None:
        live.session(request.session_hash).start()

    def on_stop(request: gr.Request) -> None:
        session = live.session(request.session_hash)
        session.stop()
        time.sleep(STOP_GRACE_S)
        session.flush()

    def on_clear(request: gr.Request) -> str:
        live.session(request.session_hash).clear()
        return ""

    def on_select(model_id: str) -> None:
        live.select(find_model(models, model_id))

    def refresh(seen_changes: int, request: gr.Request) -> tuple:
        status = status_line(*live.status(request.session_hash))
        text = live.session(request.session_hash).text

        model = live.model_state()
        model_status = status_line(model.state, model.message)
        if model.selected:
            about = f"License: {model.selected.license}. {model.selected.notes}"
            model_status += f'<p class="note">{html.escape(about)}</p>'
        # Redrawing the list closes it, so do that only when something changed.
        selector = gr.skip()
        if model.changes != seen_changes:
            selector = gr.update(
                choices=choices(),
                value=model.selected.id if model.selected else None,
                interactive=not model.is_loading,
            )
        return status, text, model_status, selector, model.changes

    def on_close(request: gr.Request) -> None:
        live.close(request.session_hash)

    with gr.Blocks(title="vidislov lab", analytics_enabled=False) as page:
        with gr.Tab("Live"):
            seen_changes = gr.State(-1)
            with gr.Row():
                with gr.Column(scale=1, min_width=280):
                    microphone = gr.Audio(
                        label="Microphone", sources=["microphone"], streaming=True, type="filepath"
                    )
                    with gr.Column(elem_classes=["states", "live-status"]):
                        status = gr.HTML()
                    selector = gr.Dropdown(
                        label="Model (shared by all open pages)",
                        choices=choices(),
                        value=None,
                        filterable=False,
                        interactive=False,  # until the first refresh
                    )
                    with gr.Column(elem_classes="states"):
                        model_status = gr.HTML()
                    clear = gr.Button("Clear text")
                with gr.Column(scale=3, min_width=320):
                    captions = gr.Textbox(
                        label="Text",
                        elem_id="captions",
                        lines=10,
                        max_lines=10,
                        interactive=False,
                        autoscroll=True,
                    )
        with gr.Tab("Training") as training:
            build_training_tab(training, storage, comparison, models)
        with gr.Tab("Analytics"):
            gr.Markdown(
                "Not built yet. This tab will compare the models on recordings of the test voices."
            )

        microphone.start_recording(on_start, **QUICK)
        # Without a time limit the stream runs until the user stops it.
        microphone.stream(on_audio, microphone, stream_every=CHUNK_S, time_limit=None, **QUICK)
        microphone.stop_recording(on_stop, **QUICK)
        clear.click(on_clear, outputs=captions, **QUICK)
        selector.input(on_select, selector, **QUICK)
        gr.Timer(REFRESH_S).tick(
            refresh,
            inputs=seen_changes,
            outputs=[status, captions, model_status, selector, seen_changes],
            **QUICK,
        )
        page.unload(on_close)
    return page


def main() -> None:
    load_dotenv(".env")
    models = read_models()
    # A private folder, removed at exit, for the audio pieces Gradio writes to disk.
    with tempfile.TemporaryDirectory(prefix="vidislov-lab-", ignore_cleanup_errors=True) as temp:
        os.environ["GRADIO_TEMP_DIR"] = temp
        load = SharedModels(load_model)
        busy = threading.Lock()
        live = LiveService(load, busy)
        live.start()
        live.select(find_model(models, DEFAULT_MODEL))
        page = build_page(live, models, Storage(), Comparison(load, busy))
        page.launch(
            server_name="127.0.0.1",
            share=False,
            inbrowser=True,
            css=CSS,
            theme=THEME,
            footer_links=["settings"],
            # Gradio would keep recordings and texts in the browser, out of reach of deletion.
            run_history=False,
        )


if __name__ == "__main__":
    main()
