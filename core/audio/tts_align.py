#!/usr/bin/env python3
"""
explainer-video · core/audio/tts_align.py
Free Neural TTS & Timestamp Alignment (captions.json + .srt):
1. Default: VieNeu running locally (.vieneu/, voice "Hải Đăng", Vietnamese + English), one cue per line.
2. Backup, only with `--engine edge`: edge-tts (sends the script to Microsoft), word-level cues.
3. `--offline`: macOS `say`, or a SILENT timing track elsewhere. For tests and previews only.
A failing engine exits with an error; it never switches engine or produces silence on its own.
"""

import argparse
import asyncio
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path


VIENEU_VOICE = "Hải Đăng"
LINE_GAP = 0.16  # seconds of silence between lines

EDGE_VOICES = {
    "vi": "vi-VN-NamMinhNeural",
    "en": "en-US-ChristopherNeural",
    "en-female": "en-US-AriaNeural",
    "zh": "zh-CN-YunxiNeural",
    "zh-female": "zh-CN-XiaoxiaoNeural",
}


def format_srt_time(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    hrs = ms_total // 3600000
    rem = ms_total % 3600000
    mins = rem // 60000
    rem %= 60000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def write_srt(cues: list, srt_path: str, offset: float = 0.0):
    lines = []
    for idx, c in enumerate(cues, 1):
        lines.append(str(idx))
        lines.append(f"{format_srt_time(c['start'] + offset)} --> {format_srt_time(c['end'] + offset)}")
        lines.append(c["text"])
        lines.append("")
    os.makedirs(os.path.dirname(os.path.abspath(srt_path)), exist_ok=True)
    with open(srt_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


async def synthesize_edge_tts(text: str, voice: str, rate: str, out_mp3: str):
    import edge_tts

    communicate = edge_tts.Communicate(text, voice=voice, rate=rate, boundary="WordBoundary")
    words = []
    sentences = []
    with open(out_mp3, "wb") as audio_f:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                audio_f.write(chunk["data"])
            elif ctype == "WordBoundary":
                offset_s = chunk["offset"] / 10_000_000.0
                dur_s = chunk["duration"] / 10_000_000.0
                words.append({"text": chunk["text"], "start": round(offset_s, 3), "end": round(offset_s + dur_s, 3)})
            elif ctype == "SentenceBoundary":
                offset_s = chunk["offset"] / 10_000_000.0
                dur_s = chunk["duration"] / 10_000_000.0
                sentences.append({"text": chunk["text"], "start": round(offset_s, 3), "end": round(offset_s + dur_s, 3)})
    return words, sentences


def group_words_to_cues(words: list, max_words: int = 7) -> list:
    if not words:
        return []
    cues = []
    buf = []
    for w in words:
        buf.append(w)
        punct = w["text"].endswith((".", "!", "?", ",", ";", ":", "。", "！", "？"))
        if len(buf) >= max_words or (punct and len(buf) >= 3):
            cues.append({
                "start": buf[0]["start"],
                "end": max(buf[-1]["end"], round(buf[0]["start"] + 0.45, 3)),
                "text": " ".join(x["text"] for x in buf),
                "words": buf[:],
            })
            buf.clear()
    if buf:
        cues.append({
            "start": buf[0]["start"],
            "end": max(buf[-1]["end"], round(buf[0]["start"] + 0.45, 3)),
            "text": " ".join(x["text"] for x in buf),
            "words": buf[:],
        })
    return cues


def probe_duration(media_path: str) -> float:
    out = subprocess.check_output([
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        media_path,
    ], text=True).strip()
    return float(out)


def fallback_offline_tts(text: str, out_wav: str, lang: str) -> tuple:
    """Offline fallback using macOS `say` if available, else clean silence paced at natural WPM.

    Returns (duration, cues, voice). `voice` is None when the track is silent.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    clauses = [s.strip() for s in text.replace("。", ".").replace("！", "!").split(".") if s.strip()]
    if not clauses:
        clauses = [text.strip() or "Explainer video"]

    if platform.system().lower() == "darwin" and shutil.which("say"):
        with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf:
            tmp_aiff = tf.name
        try:
            voice = "Tingting" if lang.startswith("zh") else "Samantha"
            subprocess.run(["say", "-v", voice, "-o", tmp_aiff, text], check=True)
            subprocess.run([
                "ffmpeg", "-y", "-i", tmp_aiff, "-ar", "48000", "-ac", "2", out_wav
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            dur = probe_duration(out_wav)
        finally:
            if os.path.exists(tmp_aiff):
                os.unlink(tmp_aiff)
    else:
        # Pure deterministic silent timing track (155 WPM)
        voice = None
        word_count = max(4, len(text.split()))
        dur = max(2.5, word_count / 2.6)
        subprocess.run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={dur:.2f}", out_wav
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    total_chars = sum(len(c) for c in clauses) or 1
    cursor = 0.08
    cues = []
    usable = max(1.0, dur - 0.2)
    for cl in clauses:
        seg_d = usable * (len(cl) / total_chars)
        cues.append({
            "start": round(cursor, 3),
            "end": round(cursor + seg_d - 0.04, 3),
            "text": cl,
        })
        cursor += seg_d
    return dur, cues, voice


class TTSError(RuntimeError):
    pass


def synthesize_with_retry(text: str, voice: str, rate: str, out_mp3: str, attempts: int = 2) -> tuple:
    """Try again after a dropped connection or cut-off audio. A missing package or a malformed voice name fails at once."""
    for attempt in range(1, attempts + 1):
        try:
            return asyncio.run(synthesize_edge_tts(text, voice, rate, out_mp3))
        except (ImportError, TypeError, ValueError):
            raise
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(2)


def synthesize_edge(text: str, voice: str, rate: str, out_wav: str) -> tuple:
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        tmp_mp3 = tf.name
    try:
        try:
            words, sentences = synthesize_with_retry(text, voice, rate, tmp_mp3)
        except Exception as err:
            raise TTSError(f"edge-tts failed: {type(err).__name__}: {err}") from err
        if os.path.getsize(tmp_mp3) <= 512:
            raise TTSError("edge-tts returned no audio")
        subprocess.run([
            "ffmpeg", "-y", "-i", tmp_mp3, "-ar", "48000", "-ac", "2", out_wav
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return probe_duration(out_wav), group_words_to_cues(words) if words else sentences, words
    finally:
        if os.path.exists(tmp_mp3):
            os.unlink(tmp_mp3)


def split_lines(text: str) -> list:
    """One cue per non-empty line; a single-line script is split into sentences."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) == 1:
        lines = [x.strip() for x in re.split(r"(?<=[.!?…])\s+", lines[0]) if x.strip()]
    return lines


def find_vieneu_home() -> Path:
    if os.environ.get("VIENEU_HOME"):
        candidates = [Path(os.environ["VIENEU_HOME"])]
    else:
        candidates = [Path(__file__).resolve().parents[3] / ".vieneu", Path.cwd() / ".vieneu"]
    for home in candidates:
        if vieneu_python(home).exists():
            return home.resolve()
    raise TTSError("VieNeu not found (looked in: " + ", ".join(map(str, candidates)) + "). Set VIENEU_HOME.")


def vieneu_python(home: Path) -> Path:
    return home / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def synthesize_vieneu(texts: list, voice: str, out_wavs: list) -> list:
    """One WAV per text, loading the model once. Measured line lengths give the cue times. Returns [(duration, cues)]."""
    groups = [split_lines(text) for text in texts]
    home = find_vieneu_home()
    results = []
    with tempfile.TemporaryDirectory(prefix="vieneu-") as tmp:
        job = json.dumps({"voice": voice, "lines": [ln for g in groups for ln in g], "out_dir": tmp}, ensure_ascii=False)
        res = subprocess.run(
            [str(vieneu_python(home)), str(Path(__file__).with_name("vieneu_worker.py"))],
            input=job.encode("utf-8"), capture_output=True,
            env={**os.environ, "VIENEU_HOME": str(home), "PYTHONIOENCODING": "utf-8"},
        )
        if res.returncode != 0:
            raise TTSError("VieNeu failed:\n" + res.stderr.decode("utf-8", "replace")[-2000:])

        n = 0
        for lines, out_wav in zip(groups, out_wavs):
            pcm, params, cursor, cues = bytearray(), None, 0.0, []
            for i, line in enumerate(lines):
                with wave.open(os.path.join(tmp, f"{n:04d}.wav"), "rb") as w:
                    params = params or w.getparams()
                    frames = w.readframes(w.getnframes())
                    dur = w.getnframes() / w.getframerate()
                n += 1
                if i:
                    gap = int(LINE_GAP * params.framerate)
                    pcm += bytes(gap * params.nchannels * params.sampwidth)
                    cursor += gap / params.framerate
                cues.append({"start": round(cursor, 3), "end": round(cursor + dur, 3), "text": line})
                pcm += frames
                cursor += dur
            joined = os.path.join(tmp, "joined.wav")
            with wave.open(joined, "wb") as w:
                w.setnchannels(params.nchannels)
                w.setsampwidth(params.sampwidth)
                w.setframerate(params.framerate)
                w.writeframes(bytes(pcm))
            subprocess.run([
                "ffmpeg", "-y", "-i", joined, "-ar", "48000", "-ac", "2", out_wav
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            results.append((probe_duration(out_wav), cues))
    return results


def synthesize_texts(texts: list, out_wavs: list, lang: str = "vi", voice: str = None, rate: str = "+0%", force_offline: bool = False, engine: str = "vieneu") -> list:
    """Speak each text into its own 48 kHz stereo WAV. Returns one payload per text."""
    if force_offline:
        engine_used = "offline-fallback"
        parts = []
        for text, out_wav in zip(texts, out_wavs):
            dur, cues, voice = fallback_offline_tts(text, out_wav, lang)
            parts.append((dur, cues, []))
    elif engine == "edge":
        engine_used = "edge-tts"
        voice = voice or EDGE_VOICES.get(lang)
        if not voice:
            raise TTSError(f"No default edge-tts voice for --lang {lang}; pass --voice.")
        parts = [synthesize_edge(text, voice, rate, out_wav) for text, out_wav in zip(texts, out_wavs)]
    else:
        engine_used = "vieneu"
        voice = voice or VIENEU_VOICE
        if lang.split("-")[0] not in ("vi", "en"):
            raise TTSError(f"VieNeu reads Vietnamese and English only, not '{lang}'. Use --engine edge.")
        if voice.endswith("Neural"):
            raise TTSError(f"'{voice}' is an edge-tts voice. Add --engine edge to use it.")
        if rate != "+0%":
            raise TTSError("--rate only works with --engine edge.")
        parts = [(dur, cues, []) for dur, cues in synthesize_vieneu(texts, voice, out_wavs)]
    return [
        {"engine": engine_used, "voice": voice, "duration": round(dur, 3), "cues": cues, "words": words}
        for dur, cues, words in parts
    ]


def generate_voiceover(text: str, out_wav: str, out_json: str = None, out_srt: str = None, srt_offset: float = 0.0, **speech) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    payload = synthesize_texts([text], [out_wav], **speech)[0]
    write_captions(payload, out_json, out_srt, srt_offset)
    return payload


def write_captions(payload: dict, out_json: str = None, out_srt: str = None, srt_offset: float = 0.0):
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    if out_srt and payload["cues"]:
        write_srt(payload["cues"], out_srt, srt_offset)


def read_lines(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        lines = json.load(f)
    if not isinstance(lines, list) or not lines:
        raise SystemExit("Narration lines must be a list of { at, text }")
    for n, line in enumerate(lines, 1):
        at, text = (line.get("at"), line.get("text")) if isinstance(line, dict) else (None, None)
        if not isinstance(at, (int, float)) or not 0 <= at < float("inf") or not isinstance(text, str) or not text.strip():
            raise SystemExit(f'Narration line {n} needs "at" (seconds, 0 or more) and "text"')
    lines = sorted(lines, key=lambda line: line["at"])
    for line, following in zip(lines, lines[1:]):
        if line["at"] == following["at"]:
            raise SystemExit(f'Two narration lines start at {line["at"]:g} s')
    return lines


def shift_times(items: list, by: float) -> list:
    shifted = []
    for item in items:
        moved = {**item, "start": round(item["start"] + by, 3), "end": round(item["end"] + by, 3)}
        if "words" in item:
            moved["words"] = shift_times(item["words"], by)
        shifted.append(moved)
    return shifted


def generate_timed_voiceover(lines: list, out_wav: str, out_json: str = None, out_srt: str = None, film_duration: float = None, srt_offset: float = 0.0, **speech) -> dict:
    """Speak each line at its own time and join them into one track. All times are seconds into that track."""
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    rate, frame_bytes = 48000, 4  # what synthesize_texts writes: 48 kHz, stereo, 16 bit
    limits = [line["at"] for line in lines[1:]] + [film_duration]
    if film_duration is not None and lines[-1]["at"] >= film_duration:
        raise SystemExit(f'The narration line at {lines[-1]["at"]:g} s starts after the film ends at {film_duration:g} s')
    too_long, cut = [], []
    with tempfile.TemporaryDirectory() as tmp:
        part_wavs = [os.path.join(tmp, f"{n}.wav") for n in range(len(lines))]
        parts = synthesize_texts([line["text"] for line in lines], part_wavs, **speech)
        with wave.open(out_wav, "wb") as track:
            track.setparams((2, 2, rate, 0, "NONE", "not compressed"))
            written = 0
            for n, (line, limit, part, part_wav) in enumerate(zip(lines, limits, parts, part_wavs), 1):
                spoken = part["cues"][-1]["end"] if part["cues"] else part["duration"]
                room = limit - line["at"] if limit is not None else spoken
                if spoken > room:
                    what = "the film ends" if n == len(lines) else "the next line starts"
                    note = f'the line at {line["at"]:g} s ("{line["text"][:40]}") is {spoken - room:.2f} s too long, {what} at {limit:g} s'
                    (cut if part["engine"] == "offline-fallback" else too_long).append(note)
                    part["cues"] = [{**cue, "end": min(cue["end"], room)} for cue in part["cues"] if room - cue["start"] >= 0.1]
                with wave.open(part_wav, "rb") as clip:
                    sound = clip.readframes(clip.getnframes())
                start = round(line["at"] * rate)
                track.writeframes(bytes((start - written) * frame_bytes))
                if limit is not None:
                    sound = sound[: (round(limit * rate) - start) * frame_bytes]  # only the quiet tail, when the line fits
                track.writeframes(sound)
                written = start + len(sound) // frame_bytes

    if too_long:
        raise SystemExit("Narration does not fit: " + "; ".join(too_long))
    if cut:
        print(f"WARNING: The offline voice was cut, the neural voice may fit: {'; '.join(cut)}", file=sys.stderr)

    payload = {
        "engine": parts[0]["engine"],
        "voice": parts[0]["voice"],
        "duration": round(written / rate, 3),
        "cues": [cue for line, part in zip(lines, parts) for cue in shift_times(part["cues"], line["at"])],
        "words": [word for line, part in zip(lines, parts) for word in shift_times(part["words"], line["at"])],
    }
    write_captions(payload, out_json, out_srt, srt_offset)
    return payload


def main():
    sys.stderr.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Generate neural TTS voiceover + aligned captions")
    p.add_argument("--text", help="Narration script text")
    p.add_argument("--script-file", help="Path to text file containing narration, or - for stdin")
    p.add_argument("--lines-file", help="JSON list of { at, text }: speak each line at its own time")
    p.add_argument("--film-duration", type=float, default=None, help="With --lines-file: the last line must end before this time")
    p.add_argument("--lang", default="vi", help="vi or en for VieNeu; vi, en, en-female, zh, zh-female for edge")
    p.add_argument("--engine", choices=["vieneu", "edge"], default="vieneu", help="edge sends the script to Microsoft")
    p.add_argument("--voice", default=None, help="Voice name for the chosen engine (VieNeu default: Hải Đăng)")
    p.add_argument("--rate", default="+0%", help="edge only: speech rate adjustment, e.g. +5%%")
    p.add_argument("--offline", action="store_true", help="Test only: macOS say, or a silent track on other systems")
    p.add_argument("--out-wav", required=True, help="Output 48kHz stereo WAV path")
    p.add_argument("--out-json", default=None, help="Output aligned captions JSON path")
    p.add_argument("--out-srt", default=None, help="Output SRT subtitle path")
    p.add_argument("--srt-offset", type=float, default=0.0, help="Seconds before the voice starts in the film, added to the SRT times")
    args = p.parse_args()

    text = args.text
    if args.script_file == "-":
        text = sys.stdin.buffer.read().decode("utf-8").strip()
    elif args.script_file:
        with open(args.script_file, "r", encoding="utf-8") as f:
            text = f.read().strip()
    if not text and not args.lines_file:
        raise SystemExit("Provide --text, --script-file or --lines-file")

    options = {
        "out_wav": args.out_wav,
        "out_json": args.out_json,
        "out_srt": args.out_srt,
        "lang": args.lang,
        "voice": args.voice,
        "rate": args.rate,
        "force_offline": args.offline,
        "engine": args.engine,
        "srt_offset": args.srt_offset,
    }
    try:
        if args.lines_file:
            res = generate_timed_voiceover(read_lines(args.lines_file), film_duration=args.film_duration, **options)
        else:
            res = generate_voiceover(text, **options)
    except TTSError as err:
        raise SystemExit(f"[tts_align] {err}")
    print(json.dumps({
        "ok": True,
        "engine": res["engine"],
        "voice": res["voice"],
        "duration": res["duration"],
        "cues": len(res["cues"]),
    }))


if __name__ == "__main__":
    main()
