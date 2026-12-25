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


class TTSError(RuntimeError):
    pass


def format_srt_time(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    hrs = ms_total // 3600000
    rem = ms_total % 3600000
    mins = rem // 60000
    rem %= 60000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def write_srt(cues: list, srt_path: str):
    lines = []
    for idx, c in enumerate(cues, 1):
        lines.append(str(idx))
        lines.append(f"{format_srt_time(c['start'])} --> {format_srt_time(c['end'])}")
        lines.append(c["text"])
        lines.append("")
    os.makedirs(os.path.dirname(os.path.abspath(srt_path)), exist_ok=True)
    with open(srt_path, "w", encoding="utf-8") as f:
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
    """Offline fallback using macOS `say` if available, else clean silence paced at natural WPM."""
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    clauses = [s.strip() for s in text.replace("。", ".").replace("！", "!").split(".") if s.strip()]
    if not clauses:
        clauses = [text.strip() or "Explainer video"]

    if platform.system().lower() == "darwin" and shutil.which("say"):
        with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf:
            tmp_aiff = tf.name
        try:
            voice_arg = ["-v", "Tingting"] if lang.startswith("zh") else ["-v", "Samantha"]
            subprocess.run(["say", *voice_arg, "-o", tmp_aiff, text], check=True)
            subprocess.run([
                "ffmpeg", "-y", "-i", tmp_aiff, "-ar", "48000", "-ac", "2", out_wav
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            dur = probe_duration(out_wav)
        finally:
            if os.path.exists(tmp_aiff):
                os.unlink(tmp_aiff)
    else:
        # Pure deterministic silent timing track (155 WPM)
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
    return dur, cues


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


def synthesize_vieneu(text: str, voice: str, out_wav: str) -> tuple:
    """Synthesize line by line; measured line lengths give the cue times."""
    lines = split_lines(text)
    home = find_vieneu_home()
    with tempfile.TemporaryDirectory(prefix="vieneu-") as tmp:
        job = json.dumps({"voice": voice, "lines": lines, "out_dir": tmp}, ensure_ascii=False)
        res = subprocess.run(
            [str(vieneu_python(home)), str(Path(__file__).with_name("vieneu_worker.py"))],
            input=job.encode("utf-8"), capture_output=True,
            env={**os.environ, "VIENEU_HOME": str(home), "PYTHONIOENCODING": "utf-8"},
        )
        if res.returncode != 0:
            raise TTSError("VieNeu failed:\n" + res.stderr.decode("utf-8", "replace")[-2000:])

        pcm, params, cursor, cues = bytearray(), None, 0.0, []
        for i, line in enumerate(lines):
            with wave.open(os.path.join(tmp, f"{i:04d}.wav"), "rb") as w:
                params = params or w.getparams()
                frames = w.readframes(w.getnframes())
                dur = w.getnframes() / w.getframerate()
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
    return probe_duration(out_wav), cues


def synthesize_edge(text: str, voice: str, rate: str, out_wav: str) -> tuple:
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        tmp_mp3 = tf.name
    try:
        try:
            words, sentences = asyncio.run(synthesize_edge_tts(text, voice, rate, tmp_mp3))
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


def generate_voiceover(text: str, out_wav: str, out_json: str = None, out_srt: str = None, lang: str = "vi", voice: str = None, rate: str = "+0%", force_offline: bool = False, engine: str = "vieneu") -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    words = []

    if force_offline:
        engine_used = "offline-fallback"
        chosen_voice = None
        dur, cues = fallback_offline_tts(text, out_wav, lang)
    elif engine == "edge":
        engine_used = "edge-tts"
        chosen_voice = voice or EDGE_VOICES.get(lang)
        if not chosen_voice:
            raise TTSError(f"No default edge-tts voice for --lang {lang}; pass --voice.")
        dur, cues, words = synthesize_edge(text, chosen_voice, rate, out_wav)
    else:
        engine_used = "vieneu"
        chosen_voice = voice or VIENEU_VOICE
        if lang.split("-")[0] not in ("vi", "en"):
            raise TTSError(f"VieNeu reads Vietnamese and English only, not '{lang}'. Use --engine edge.")
        if chosen_voice.endswith("Neural"):
            raise TTSError(f"'{chosen_voice}' is an edge-tts voice. Add --engine edge to use it.")
        if rate != "+0%":
            raise TTSError("--rate only works with --engine edge.")
        dur, cues = synthesize_vieneu(text, chosen_voice, out_wav)

    payload = {
        "engine": engine_used,
        "voice": chosen_voice,
        "duration": round(dur, 3),
        "cues": cues,
        "words": words,
    }
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    if out_srt and cues:
        write_srt(cues, out_srt)
    return payload


def main():
    p = argparse.ArgumentParser(description="Generate neural TTS voiceover + word-aligned captions")
    p.add_argument("--text", help="Narration script text")
    p.add_argument("--script-file", help="Path to text file containing narration, or - for stdin")
    p.add_argument("--lang", default="vi", help="vi or en for VieNeu; vi, en, en-female, zh, zh-female for edge")
    p.add_argument("--engine", choices=["vieneu", "edge"], default="vieneu", help="edge sends the script to Microsoft")
    p.add_argument("--voice", default=None, help="Voice name for the chosen engine (VieNeu default: Hải Đăng)")
    p.add_argument("--rate", default="+0%", help="edge only: speech rate adjustment, e.g. +5%%")
    p.add_argument("--offline", action="store_true", help="Test only: macOS say, or a silent track on other systems")
    p.add_argument("--out-wav", required=True, help="Output 48kHz stereo WAV path")
    p.add_argument("--out-json", default=None, help="Output aligned captions JSON path")
    p.add_argument("--out-srt", default=None, help="Output SRT subtitle path")
    args = p.parse_args()

    text = args.text
    if args.script_file == "-":
        text = sys.stdin.buffer.read().decode("utf-8").strip()
    elif args.script_file:
        with open(args.script_file, "r", encoding="utf-8") as f:
            text = f.read().strip()
    if not text:
        raise SystemExit("Provide --text or --script-file")

    try:
        res = generate_voiceover(
            text=text,
            out_wav=args.out_wav,
            out_json=args.out_json,
            out_srt=args.out_srt,
            lang=args.lang,
            voice=args.voice,
            rate=args.rate,
            force_offline=args.offline,
            engine=args.engine,
        )
    except TTSError as err:
        sys.stderr.reconfigure(encoding="utf-8")
        raise SystemExit(f"[tts_align] {err}")
    print(json.dumps({"ok": True, "engine": res["engine"], "duration": res["duration"], "cues": len(res["cues"])}))


if __name__ == "__main__":
    main()
