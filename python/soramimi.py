#!/usr/bin/env python3
"""手元の音声ファイルを「空耳っぽいカタカナ」にする道具。

音声はこの PC の中だけで処理する。URL は受け取らない。曲名の検索や外部送信はしない。
"""
import argparse
import json
import os
import re
import subprocess
import sys

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".opus", ".wma", ".mp4"}
URL_RE = re.compile(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*://|www\.)")


def to_katakana(text):
    """ひらがなをカタカナにする(それ以外はそのまま)。"""
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


def clean_text(text):
    """記号・空白を取り除く(文字・数字・長音だけ残す)。"""
    return "".join(c for c in text if c == "ー" or c.isalnum())


def collapse_repeats(text, max_repeat=2):
    """同じ並びの暴走(認識器の繰り返し)を max_repeat 回までに縮める。"""
    return re.sub(r"(.{1,24}?)\1{%d,}" % max_repeat, lambda m: m.group(1) * max_repeat, text)


def normalize_reading(parts):
    """読みの断片をカタカナにして、記号を掃除し、空白でつなぐ。"""
    out = [clean_text(to_katakana(p)) for p in parts]
    return collapse_repeats(" ".join(p for p in out if p))


def format_time(sec):
    tenths = int(round(sec * 10))
    m, rest = divmod(tenths, 600)
    return f"{m:02d}:{rest / 10:04.1f}"


def clip_range(start, end, duration):
    """--start / --end を検査して、実際に使う (開始, 終了) 秒を返す。"""
    s = 0.0 if start is None else float(start)
    e = duration if end is None else float(end)
    if s < 0 or e < 0:
        raise ValueError("秒は 0 以上にしてください")
    if s >= duration:
        raise ValueError("--start が音声の長さ以上です")
    e = min(e, duration)
    if e <= s:
        raise ValueError("--end は --start より後にしてください")
    return s, e


def validate_input_path(arg):
    """ローカルの音声ファイルだけ受け付ける。URL は断る。"""
    if URL_RE.match(arg):
        raise ValueError("URL は使えません。手元の音声ファイルのパスを渡してください")
    if not os.path.isfile(arg):
        raise ValueError(f"ファイルが見つかりません: {arg}")
    if os.path.splitext(arg)[1].lower() not in AUDIO_EXTS:
        raise ValueError("音声ファイル(mp3 / wav / m4a など)ではありません")
    return arg


def probe_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def make_whisper_transcriber(model_name):
    """faster-whisper を日本語固定で回す認識器を作る(初回はモデルが自動で落ちる)。"""
    import numpy as np
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device="cpu", compute_type="int8")

    def transcribe(path, start, end, language, temperature):
        # ffmpeg で 16kHz モノラルに直して配列で渡す(faster-whisper 側の音声読み込みに頼らない)
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(start), "-to", str(end), "-i", path,
             "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
            capture_output=True, check=True,
        ).stdout
        audio = np.frombuffer(raw, dtype=np.float32)
        segs, _ = model.transcribe(
            audio, language=language, temperature=temperature,
            condition_on_previous_text=False, vad_filter=False,
        )
        return [(start + g.start, start + g.end, g.text) for g in segs]

    return transcribe


def make_reader():
    """漢字かなまじり文を、カタカナの読みの断片にする。"""
    import pykakasi

    kks = pykakasi.kakasi()
    return lambda text: [item["kana"] for item in kks.convert(text)]


def run(path, start=None, end=None, candidates=1, transcribe=None, reader=None,
        duration=None, model="tiny"):
    """区間ごとの空耳の案を返す。transcribe / reader を渡すと差し替えられる。"""
    if duration is None:
        duration = probe_duration(path)
    s, e = clip_range(start, end, duration)
    if transcribe is None:
        transcribe = make_whisper_transcriber(model)
    if reader is None:
        try:
            reader = make_reader()
        except ImportError:
            reader = lambda t: [t]
    temps = [0.0] + [round(0.3 * i, 1) for i in range(1, max(candidates, 1))]
    by_seg = {}
    for temp in temps:
        for a, b, text in transcribe(path, s, e, "ja", temp):
            key = round(a, 1)  # 開始が同じなら同じ区間の別案として束ねる
            kana = normalize_reading(reader(text))
            if not kana:
                continue
            lst = by_seg.setdefault(key, {"end": b, "c": []})["c"]
            if kana not in [c["text"] for c in lst]:
                lst.append({"text": kana, "chars": len(kana.replace(" ", ""))})
    return [{"start": k, "end": v["end"], "candidates": v["c"]} for k, v in sorted(by_seg.items())]


def format_text(results):
    lines = []
    for seg in results:
        head = f"{format_time(seg['start'])}-{format_time(seg['end'])}"
        for i, c in enumerate(seg["candidates"]):
            lead = head if i == 0 else " " * len(head)
            lines.append(f"{lead}  {c['text']}  ({c['chars']}字)")
    return "\n".join(lines)


def parse_time(s):
    """「分:秒」「時:分:秒」「秒」を秒にする(例: 22:00 → 1320)。秒には小数も使える。"""
    bad = argparse.ArgumentTypeError(f"時刻の書き方が違います: {s}(例: 22:00・1:02:03・1320)")
    parts = str(s).strip().split(":")
    if not parts or len(parts) > 3 or any(p == "" for p in parts):
        raise bad
    total = 0.0
    for i, p in enumerate(parts):
        if i < len(parts) - 1 and not p.isdigit():
            raise bad
        try:
            v = float(p)
        except ValueError:
            raise bad
        if v != v or v in (float("inf"),) or v < 0 or (i > 0 and v >= 60):
            raise bad
        total = total * 60 + v
    return total


def format_json(results):
    return json.dumps(results, ensure_ascii=False, indent=2)


def main(argv=None):
    p = argparse.ArgumentParser(description="手元の音声ファイルを空耳っぽいカタカナにする")
    p.add_argument("audio", help="手元の音声ファイルのパス(URL は不可)")
    p.add_argument("--start", type=parse_time, help="開始の時刻(22:00・1:02:03・1320 のどれでも)")
    p.add_argument("--end", type=parse_time, help="終了の時刻(22:30・1:02:33・1350 のどれでも)")
    p.add_argument("--model", default="tiny", help="モデル名(既定 tiny)")
    p.add_argument("--candidates", type=int, default=1, help="案の数(温度を変えて作る)")
    p.add_argument("--json", action="store_true", help="JSON で出す")
    a = p.parse_args(argv)
    try:
        validate_input_path(a.audio)
        if a.candidates < 1:
            raise ValueError("--candidates は 1 以上")
        res = run(a.audio, a.start, a.end, a.candidates, model=a.model)
    except (ValueError, ImportError, subprocess.CalledProcessError, OSError) as ex:
        print(f"エラー: {ex}", file=sys.stderr)
        return 1
    print(format_json(res) if a.json else format_text(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
