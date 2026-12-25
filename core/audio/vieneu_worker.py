"""Tạo từng câu bằng VieNeu. Do tts_align.py gọi, chạy bằng Python trong .vieneu/venv.

Đọc JSON từ stdin: {"voice": ..., "lines": [...], "out_dir": ...}; ghi 0000.wav, 0001.wav, ...
"""
import json
import os
import sys
from pathlib import Path

HOME = Path(os.environ["VIENEU_HOME"])
# Phải đặt trước khi import vieneu.
os.environ.setdefault("HF_HOME", str(HOME / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from vieneu import Vieneu  # noqa: E402

job = json.loads(sys.stdin.buffer.read().decode("utf-8"))
tts = Vieneu()
ids = [v[1] if isinstance(v, tuple) else v for v in tts.list_preset_voices()]
if job["voice"] not in ids:
    sys.exit(f"Không có giọng '{job['voice']}'. Có sẵn: {', '.join(ids)}")
for i, line in enumerate(job["lines"]):
    audio = tts.infer(line, voice=job["voice"])
    if len(audio) == 0:
        sys.exit(f"VieNeu trả về âm thanh rỗng cho câu: {line}")
    tts.save(audio, str(Path(job["out_dir"]) / f"{i:04d}.wav"))
