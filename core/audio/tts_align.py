#!/usr/bin/env python3
"""
explainer-video · core/audio/tts_align.py
Free Neural TTS & Word/Sentence Timestamp Alignment:
1. Primary: edge-tts (zero API key, neural English & Chinese voices + exact boundary cues -> captions.json + .srt).
2. Offline Fallback: macOS `say` + FFmpeg (guarantees local offline tests & previews always succeed).
"""

import argparse
import asyncio
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import wave


DEFAULT_VOICES = {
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


def generate_voiceover(text: str, out_wav: str, out_json: str = None, out_srt: str = None, lang: str = "en", voice: str = None, rate: str = "+0%", force_offline: bool = False, srt_offset: float = 0.0) -> dict:
    chosen_voice = voice or DEFAULT_VOICES.get(lang, DEFAULT_VOICES["en"])
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)

    engine_used = "edge-tts"
    fallback_reason = None
    cues = []
    words = []

    if not force_offline:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
            tmp_mp3 = tf.name
        try:
            words, sentences = synthesize_with_retry(text, chosen_voice, rate, tmp_mp3)
            if os.path.getsize(tmp_mp3) > 512:
                subprocess.run([
                    "ffmpeg", "-y", "-i", tmp_mp3, "-ar", "48000", "-ac", "2", out_wav
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                dur = probe_duration(out_wav)
                cues = group_words_to_cues(words) if words else sentences
            else:
                raise RuntimeError("Empty edge-tts stream")
        except Exception as e:
            engine_used = "offline-fallback"
            fallback_reason = f"{type(e).__name__}: {e}"
            words = []
            dur, cues, chosen_voice = fallback_offline_tts(text, out_wav, lang)
        finally:
            if os.path.exists(tmp_mp3):
                os.unlink(tmp_mp3)
    else:
        engine_used = "offline-fallback"
        dur, cues, chosen_voice = fallback_offline_tts(text, out_wav, lang)

    if fallback_reason:
        used = f"the offline voice '{chosen_voice}'" if chosen_voice else "a silent track"
        print(f"WARNING: edge-tts failed, so {used} was used instead. {fallback_reason}", file=sys.stderr)

    payload = {
        "engine": engine_used,
        "voice": chosen_voice,
        "fallbackReason": fallback_reason,
        "duration": round(dur, 3),
        "cues": cues,
        "words": words,
    }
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
    rate, frame_bytes = 48000, 4  # what generate_voiceover writes: 48 kHz, stereo, 16 bit
    limits = [line["at"] for line in lines[1:]] + [film_duration]
    if film_duration is not None and lines[-1]["at"] >= film_duration:
        raise SystemExit(f'The narration line at {lines[-1]["at"]:g} s starts after the film ends at {film_duration:g} s')
    parts, too_long, cut = [], [], []
    with tempfile.TemporaryDirectory() as tmp, wave.open(out_wav, "wb") as track:
        track.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        written = 0
        for n, (line, limit) in enumerate(zip(lines, limits), 1):
            part_wav = os.path.join(tmp, f"{n}.wav")
            part = generate_voiceover(line["text"], part_wav, **speech)
            spoken = part["cues"][-1]["end"] if part["cues"] else part["duration"]
            room = limit - line["at"] if limit is not None else spoken
            if spoken > room:
                what = "the film ends" if n == len(lines) else "the next line starts"
                note = f'the line at {line["at"]:g} s ("{line["text"][:40]}") is {spoken - room:.2f} s too long, {what} at {limit:g} s'
                (too_long if part["engine"] == "edge-tts" else cut).append(note)
                part["cues"] = [{**cue, "end": min(cue["end"], room)} for cue in part["cues"] if room - cue["start"] >= 0.1]
            parts.append(part)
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

    failed = next((n for n, part in enumerate(parts) if part["engine"] != "edge-tts"), None)
    shown = parts[failed or 0]
    payload = {
        "engine": shown["engine"],
        "voice": shown["voice"],
        "fallbackReason": f"line at {lines[failed]['at']:g} s: {shown['fallbackReason']}" if shown["fallbackReason"] else None,
        "duration": round(written / rate, 3),
        "cues": [cue for line, part in zip(lines, parts) for cue in shift_times(part["cues"], line["at"])],
        "words": [word for line, part in zip(lines, parts) for word in shift_times(part["words"], line["at"])],
    }
    write_captions(payload, out_json, out_srt, srt_offset)
    return payload


def main():
    p = argparse.ArgumentParser(description="Generate neural TTS voiceover + word-aligned captions")
    p.add_argument("--text", help="Narration script text")
    p.add_argument("--script-file", help="Path to text file containing narration")
    p.add_argument("--lines-file", help="JSON list of { at, text }: speak each line at its own time")
    p.add_argument("--film-duration", type=float, default=None, help="With --lines-file: the last line must end before this time")
    p.add_argument("--lang", default="en", help="Language preset: en, en-female, zh, zh-female")
    p.add_argument("--voice", default=None, help="Explicit edge-tts voice name")
    p.add_argument("--rate", default="+0%", help="Speech rate adjustment, e.g. +5%%")
    p.add_argument("--offline", action="store_true", help="Force local offline TTS fallback")
    p.add_argument("--out-wav", required=True, help="Output 48kHz stereo WAV path")
    p.add_argument("--out-json", default=None, help="Output aligned captions JSON path")
    p.add_argument("--out-srt", default=None, help="Output SRT subtitle path")
    p.add_argument("--srt-offset", type=float, default=0.0, help="Seconds before the voice starts in the film, added to the SRT times")
    args = p.parse_args()

    text = args.text
    if args.script_file:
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
        "srt_offset": args.srt_offset,
    }
    if args.lines_file:
        res = generate_timed_voiceover(read_lines(args.lines_file), film_duration=args.film_duration, **options)
    else:
        res = generate_voiceover(text, **options)
    print(json.dumps({
        "ok": True,
        "engine": res["engine"],
        "voice": res["voice"],
        "fallbackReason": res["fallbackReason"],
        "duration": res["duration"],
        "cues": len(res["cues"]),
    }))


if __name__ == "__main__":
    main()
