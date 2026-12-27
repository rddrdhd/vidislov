"""Command line entry point: microphone in, Czech text out."""

import argparse
import queue
import sys

from dotenv import load_dotenv

from vidislov.segmenter import BLOCK_SIZE, SAMPLE_RATE, Segmenter
from vidislov.transcriber import Transcriber


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vidislov", description="Live Czech speech-to-text")
    parser.add_argument(
        "--model",
        default="small",
        help="Whisper size (tiny, base, small, medium), Hugging Face repo or local folder "
        "in CTranslate2 format (default: small)",
    )
    parser.add_argument("--device", type=int, help="microphone number from --list-devices")
    parser.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.01,
        help="loudness that counts as speech; raise it in a noisy room (default: 0.01)",
    )
    return parser


def listen(transcriber: Transcriber, device: int | None, threshold: float) -> None:
    import sounddevice as sd

    blocks: queue.Queue = queue.Queue()

    def on_audio(indata, _frames, _time, status):
        if status:
            print(f"[audio: {status}]", file=sys.stderr)
        blocks.put(indata[:, 0].copy())

    def show(utterance):
        if utterance is not None and (text := transcriber.transcribe(utterance)):
            print(text, flush=True)

    segmenter = Segmenter(threshold=threshold)
    utterance = None
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        channels=1,
        dtype="float32",
        device=device,
        callback=on_audio,
    ):
        print("Listening. Speak Czech; press Ctrl+C to stop.", file=sys.stderr)
        try:
            while True:
                try:
                    block = blocks.get(timeout=0.2)  # the timeout keeps Ctrl+C responsive
                except queue.Empty:
                    continue
                utterance = segmenter.feed(block)
                show(utterance)
                utterance = None
        except KeyboardInterrupt:
            print("\nFinishing the last sentence. Ctrl+C again quits now.", file=sys.stderr)

    # The microphone is closed. Ctrl+C may have interrupted a transcription, and audio recorded
    # during it may still be waiting.
    show(utterance)
    while not blocks.empty():
        show(segmenter.feed(blocks.get()))
    show(segmenter.flush())


def main() -> None:
    args = build_parser().parse_args()
    load_dotenv(".env")
    # Keep Czech characters intact when output is redirected to a file on Windows.
    sys.stdout.reconfigure(encoding="utf-8")

    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return

    try:
        print(f"Loading model '{args.model}' (the first run downloads it)...", file=sys.stderr)
        listen(Transcriber(args.model), args.device, args.threshold)
    except KeyboardInterrupt:
        pass
    print("Stopped.", file=sys.stderr)


if __name__ == "__main__":
    main()
