from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Iterable, Literal, Sequence


SubtitleFormat = Literal["srt", "ass", "ssa", "vtt"]

# High-frequency Traditional + Simplified Chinese characters & punctuation used to
# reliably disambiguate Big5/CP950 vs GB18030/GBK without heavy external libs.
_COMMON_ZH_CHARS = set(
    "的一是不了人我在有他這為之大來以個中上們到說國和地也子時道出而要於就下得可你年生自會那後能對著事其里所去行過家十用發天如然作方成者多日都三小軍二無同麼經法當起與好看學進種將還分此心前面又定見只主沒公從"
    "這為來時會對說後沒還經發開點頭過個們無動面業實長問機問體最現想意給把被讓使才就都已經如果因為所以雖然但是而且然而不過只有只要除非無論不管雖然"
    "什麼怎麼為什麼哪裡誰多少幾個剛才現在以前以後馬上立刻已經曾經一直永遠從來突然忽然終於竟然難道到底簡直幾乎差不多大約左右"
    "嗎呢吧啊呀哦喔哇唉嗯嘛啦咯嘍"
    "我你他她它們咱自己大家別人誰各位朋友先生小姐老闆老師同學醫生警察"
    "電影故事時間問題地方世界生活工作關係愛情夢想希望記憶秘密真相答案選擇決定"
    "字幕翻譯校對壓制時間軸片源雙語繁體簡體中文英文"
    "的了是不在有我他这为之大来以个中上们到说国和地也子时道出而要于就下得可你年生自会那后能对着事其里所去行过家十用发天如然作方成者多日都三小军二无同么经法当起与好看学进种将还分此心前面又定见只主没公从"
    "这为来时会说后没还经发开头点动面业实长问机体最现想意给把被让使才就已经如果因为所以虽然但是而且然而不过只有只要除非无论不管"
    "什么怎么为什么哪里谁多少几个刚才现在以前以后马上立刻已经曾经一直永远从来突然忽然终于竟然难道到底简直几乎差不多大约左右"
    "电影故事时间问题地方世界生活工作关系爱情梦想希望记忆秘密真相答案选择决定"
    "字幕翻译校对压制时间轴片源双语繁体简体"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    "，。！？：「」『』、；（）《》…—,.!?:;'\"()- \n\r\t"
)

_NON_DIALOGUE_STYLE_RE = re.compile(
    r"(?:^|[_\-\s])(op|ed|lyric|lyrics|song|sign|signs|staff|title|titles|info|credit|credits|note|notes|logo|watermark|karaoke)(?:$|[_\-\s])",
    re.IGNORECASE,
)

_CREDITS_TEXT_RE = re.compile(
    r"(字幕組|字幕组|翻譯|翻译|校對|校对|時間軸|时间轴|壓制|压制|片源|後期|后期|特效|本字幕僅供|本字幕仅供|禁止用於商業|禁止用于商业|誠徵|诚征|招新)",
    re.IGNORECASE,
)

_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ASS_POS_ONLY_RE = re.compile(r"\{\\[^}]*(?:pos|move|org|clip|iclip)\([^)]*\)", re.IGNORECASE)

_SRT_TIME_RE = re.compile(
    r"^\s*(?:(\d{1,3}):)?(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-->\s*(?:(\d{1,3}):)?(\d{1,2}):(\d{1,2})[,.](\d{1,3})(?:\s+(.*))?$"
)
_VTT_TIME_RE = re.compile(
    r"^\s*(?:(\d{1,3}):)?(\d{1,2}):(\d{1,2})[.](\d{1,3})\s*-->\s*(?:(\d{1,3}):)?(\d{1,2}):(\d{1,2})[.](\d{1,3})(?:\s+(.*))?$"
)
_ASS_TIME_RE = re.compile(r"^\s*(\d{1,2}):(\d{1,2}):(\d{1,2})[.](\d{1,2})\s*$")


@dataclass
class AnchorPoint:
    orig_ms: int
    target_ms: int
    cue_index: int | None = None
    label: str = ""


@dataclass
class SyncSegment:
    start_cue_idx: int
    end_cue_idx: int
    scale: float
    offset_ms: float
    confidence: float = 1.0
    label: str = ""


@dataclass
class SubtitleCue:
    index: int
    start_ms: int
    end_ms: int
    orig_start_ms: int
    orig_end_ms: int
    text: str
    raw_payload: str
    orig_raw_payload: str
    style: str = "Default"
    layer: int = 0
    actor: str = ""
    margin_l: str = "0"
    margin_r: str = "0"
    margin_v: str = "0"
    effect: str = ""
    event_type: str = "Dialogue"
    cue_id: str = ""
    vtt_settings: str = ""
    is_dialogue: bool = True
    ass_extra_fields: dict[str, str] = field(default_factory=dict)

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)

    @property
    def orig_duration_ms(self) -> int:
        return max(0, self.orig_end_ms - self.orig_start_ms)


@dataclass
class SubtitleDocument:
    format: SubtitleFormat
    encoding: str
    newline: str
    cues: list[SubtitleCue]
    header_lines: list[str] = field(default_factory=list)
    ass_events_format: list[str] = field(
        default_factory=lambda: [
            "Layer",
            "Start",
            "End",
            "Style",
            "Name",
            "MarginL",
            "MarginR",
            "MarginV",
            "Effect",
            "Text",
        ]
    )
    ass_extra_events: list[tuple[int, str]] = field(default_factory=list)
    vtt_header_blocks: list[str] = field(default_factory=list)
    source_name: str = ""

    def dialogue_cues(self) -> list[SubtitleCue]:
        dial = [c for c in self.cues if c.is_dialogue and c.end_ms > c.start_ms]
        return dial if len(dial) >= 5 else [c for c in self.cues if c.end_ms > c.start_ms]

    def duration_ms(self) -> int:
        if not self.cues:
            return 0
        return max(c.end_ms for c in self.cues)

    def orig_duration_ms(self) -> int:
        if not self.cues:
            return 0
        return max(c.orig_end_ms for c in self.cues)


def _score_decoded_chinese(text: str) -> float:
    if not text:
        return -1e9
    sample = text[:8000]
    common = 0
    rare_cjk = 0
    pua_or_ctrl = 0
    latin_or_digit = 0
    for ch in sample:
        code = ord(ch)
        if ch in _COMMON_ZH_CHARS:
            common += 1
        elif 0x4E00 <= code <= 0x9FFF:
            rare_cjk += 1
        elif 0x3400 <= code <= 0x4DBF or 0xF900 <= code <= 0xFAFF:
            rare_cjk += 1
        elif (code < 0x20 and ch not in "\r\n\t") or (0xE000 <= code <= 0xF8FF) or ch == "\ufffd":
            pua_or_ctrl += 1
        elif 0x20 <= code <= 0x7E:
            latin_or_digit += 1
    total = max(1, len(sample))
    # Strongly prefer high concentration of common CJK characters & valid ASCII
    return (common * 2.5 + latin_or_digit * 0.4 - rare_cjk * 2.8 - pua_or_ctrl * 15.0) / total


def decode_subtitle_bytes(raw: bytes) -> tuple[str, str]:
    """Detect encoding of Chinese/multilingual subtitle bytes and decode safely."""
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="replace"), "utf-8-sig"
    if raw.startswith(b"\xff\xfe\x00\x00"):
        return raw[4:].decode("utf-32-le", errors="replace"), "utf-32-le"
    if raw.startswith(b"\x00\x00\xfe\xff"):
        return raw[4:].decode("utf-32-be", errors="replace"), "utf-32-be"
    if raw.startswith(b"\xff\xfe"):
        return raw[2:].decode("utf-16-le", errors="replace"), "utf-16-le"
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace"), "utf-16-be"

    # Check BOM-less UTF-16 by alternating null bytes
    if len(raw) >= 16:
        sample_b = raw[:2000]
        even_nulls = sample_b[0::2].count(0) / max(1, len(sample_b) // 2)
        odd_nulls = sample_b[1::2].count(0) / max(1, len(sample_b) // 2)
        if odd_nulls > 0.35 and even_nulls < 0.05:
            try:
                return raw.decode("utf-16-le"), "utf-16-le"
            except UnicodeDecodeError:
                pass
        if even_nulls > 0.35 and odd_nulls < 0.05:
            try:
                return raw.decode("utf-16-be"), "utf-16-be"
            except UnicodeDecodeError:
                pass

    # Try strict UTF-8 first
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass

    candidates = ["cp950", "big5hkscs", "gb18030", "gbk", "shift_jis", "cp1252"]
    best_score = -1e9
    best_text = ""
    best_enc = "utf-8"

    for enc in candidates:
        try:
            decoded = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        score = _score_decoded_chinese(decoded)
        # Tiny tie-break preference for cp950 over big5hkscs and gb18030 over gbk
        if enc in ("cp950", "gb18030"):
            score += 0.01
        if score > best_score:
            best_score = score
            best_text = decoded
            best_enc = "big5" if enc in ("cp950", "big5hkscs") else enc

    if best_text:
        return best_text, best_enc

    return raw.decode("utf-8", errors="replace"), "utf-8"


def _detect_newline(text: str) -> str:
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    return "\r\n" if crlf >= lf and crlf > 0 else "\n"


def _parse_hms_ms(h: str | None, m: str, s: str, frac: str) -> int:
    hours = int(h) if h is not None else 0
    mins = int(m)
    secs = int(s)
    ms = int(frac.ljust(3, "0")[:3])
    return ((hours * 3600) + (mins * 60) + secs) * 1000 + ms


def _parse_ass_time(val: str) -> int | None:
    m = _ASS_TIME_RE.match(val)
    if not m:
        return None
    hours, mins, secs, cs = (int(x) for x in m.groups())
    return ((hours * 3600) + (mins * 60) + secs) * 1000 + cs * 10


def format_srt_time(ms: int) -> str:
    ms = max(0, int(round(ms)))
    hours, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def format_vtt_time(ms: int) -> str:
    ms = max(0, int(round(ms)))
    hours, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{mins:02d}:{secs:02d}.{millis:03d}"


def format_ass_time(ms: int) -> str:
    total_cs = max(0, int(round(ms / 10.0)))
    hours, rem = divmod(total_cs, 360_000)
    mins, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{mins:02d}:{secs:02d}.{cs:02d}"


def clean_subtitle_text(raw: str, fmt: SubtitleFormat) -> str:
    text = raw
    if fmt in ("ass", "ssa"):
        text = text.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
        text = _ASS_TAG_RE.sub("", text)
    else:
        text = _ASS_TAG_RE.sub("", text)
        text = _HTML_TAG_RE.sub("", text)
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln != "")


def classify_dialogue(text: str, raw_payload: str, style: str, start_ms: int, end_ms: int) -> bool:
    dur = end_ms - start_ms
    if dur < 100 or dur > 18000:
        return False
    if style and _NON_DIALOGUE_STYLE_RE.search(style):
        return False
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith(("♪", "♫", "♬", "~♪")):
        return False
    if _CREDITS_TEXT_RE.search(stripped):
        return False
    # ASS positioning/movement sign with very short/bracketed text
    if _ASS_POS_ONLY_RE.search(raw_payload) and (len(stripped) <= 12 or stripped.startswith(("【", "[", "("))):
        return False
    return True


def detect_format(text: str, filename: str = "") -> SubtitleFormat:
    ext = Path(filename).suffix.lower()
    if ext == ".ass":
        return "ass"
    if ext == ".ssa":
        return "ssa"
    if ext == ".vtt":
        return "vtt"
    if ext == ".srt":
        return "srt"

    head = text.lstrip()[:600]
    if head.startswith("WEBVTT"):
        return "vtt"
    if "[Script Info]" in head or "[Events]" in text[:4000]:
        return "ssa" if "[V4 Styles]" in text[:4000] and "[V4+ Styles]" not in text[:4000] else "ass"
    return "srt"


def parse_subtitle_bytes(raw: bytes, filename: str = "") -> SubtitleDocument:
    text, encoding = decode_subtitle_bytes(raw)
    return parse_subtitle_text(text, encoding=encoding, filename=filename)


def parse_subtitle_file(path: str | Path) -> SubtitleDocument:
    p = Path(path)
    raw = p.read_bytes()
    doc = parse_subtitle_bytes(raw, filename=p.name)
    doc.source_name = p.name
    return doc


def parse_subtitle_text(text: str, encoding: str = "utf-8", filename: str = "") -> SubtitleDocument:
    newline = _detect_newline(text)
    fmt = detect_format(text, filename=filename)
    if fmt in ("ass", "ssa"):
        doc = _parse_ass(text, fmt=fmt, encoding=encoding, newline=newline)
    elif fmt == "vtt":
        doc = _parse_vtt(text, encoding=encoding, newline=newline)
    else:
        doc = _parse_srt(text, encoding=encoding, newline=newline)
    doc.source_name = filename
    return doc


def _parse_srt(text: str, encoding: str, newline: str) -> SubtitleDocument:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    cues: list[SubtitleCue] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        # Optional numeric index line before timestamp
        m = _SRT_TIME_RE.match(line)
        if not m and i + 1 < n and _SRT_TIME_RE.match(lines[i + 1].strip()):
            i += 1
            m = _SRT_TIME_RE.match(lines[i].strip())
        if not m:
            i += 1
            continue

        start_ms = _parse_hms_ms(m.group(1), m.group(2), m.group(3), m.group(4))
        end_ms = _parse_hms_ms(m.group(5), m.group(6), m.group(7), m.group(8))
        if end_ms < start_ms:
            end_ms = start_ms
        i += 1
        payload_lines: list[str] = []
        while i < n and lines[i].strip() != "":
            # Safety guard if missing blank line before next index+timestamp
            if (
                lines[i].strip().isdigit()
                and i + 1 < n
                and _SRT_TIME_RE.match(lines[i + 1].strip())
                and payload_lines
            ):
                break
            if _SRT_TIME_RE.match(lines[i].strip()) and payload_lines:
                break
            payload_lines.append(lines[i].rstrip())
            i += 1
        raw_payload = "\n".join(payload_lines)
        clean = clean_subtitle_text(raw_payload, "srt")
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                orig_start_ms=start_ms,
                orig_end_ms=end_ms,
                text=clean,
                raw_payload=raw_payload,
                orig_raw_payload=raw_payload,
                is_dialogue=classify_dialogue(clean, raw_payload, "Default", start_ms, end_ms),
            )
        )
    return SubtitleDocument(format="srt", encoding=encoding, newline=newline, cues=cues)


def _parse_vtt(text: str, encoding: str, newline: str) -> SubtitleDocument:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", normalized.strip())
    header_blocks: list[str] = []
    cues: list[SubtitleCue] = []

    for idx, block in enumerate(blocks):
        lines = block.split("\n")
        if idx == 0 and lines[0].strip().startswith("WEBVTT"):
            header_blocks.append(block)
            continue
        first = lines[0].strip()
        if first.startswith(("NOTE", "STYLE", "REGION")):
            header_blocks.append(block)
            continue

        cue_id = ""
        time_line_idx = 0
        m = _VTT_TIME_RE.match(lines[0])
        if not m and len(lines) > 1:
            m = _VTT_TIME_RE.match(lines[1])
            if m:
                cue_id = lines[0].strip()
                time_line_idx = 1
        if not m:
            continue

        start_ms = _parse_hms_ms(m.group(1), m.group(2), m.group(3), m.group(4))
        end_ms = _parse_hms_ms(m.group(5), m.group(6), m.group(7), m.group(8))
        if end_ms < start_ms:
            end_ms = start_ms
        settings = (m.group(9) or "").strip()
        raw_payload = "\n".join(lines[time_line_idx + 1 :])
        clean = clean_subtitle_text(raw_payload, "vtt")
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                orig_start_ms=start_ms,
                orig_end_ms=end_ms,
                text=clean,
                raw_payload=raw_payload,
                orig_raw_payload=raw_payload,
                cue_id=cue_id,
                vtt_settings=settings,
                is_dialogue=classify_dialogue(clean, raw_payload, "Default", start_ms, end_ms),
            )
        )
    if not header_blocks:
        header_blocks = ["WEBVTT"]
    return SubtitleDocument(
        format="vtt",
        encoding=encoding,
        newline=newline,
        cues=cues,
        vtt_header_blocks=header_blocks,
    )


def _parse_ass(text: str, fmt: SubtitleFormat, encoding: str, newline: str) -> SubtitleDocument:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    header_lines: list[str] = []
    events_format = [
        "Layer",
        "Start",
        "End",
        "Style",
        "Name",
        "MarginL",
        "MarginR",
        "MarginV",
        "Effect",
        "Text",
    ]
    cues: list[SubtitleCue] = []
    extra_events: list[tuple[int, str]] = []

    in_events = False
    seen_format = False

    for raw_line in lines:
        stripped = raw_line.strip()
        if not in_events:
            header_lines.append(raw_line)
            if stripped.lower() == "[events]":
                in_events = True
            continue

        if stripped.startswith("[") and stripped.endswith("]"):
            # Another section after [Events] (rare, e.g. [Aegisub Extradata])
            extra_events.append((len(cues), raw_line))
            in_events = False
            continue

        if not seen_format and stripped.lower().startswith("format:"):
            fmt_str = stripped.split(":", 1)[1]
            events_format = [col.strip() for col in fmt_str.split(",") if col.strip()]
            header_lines.append(raw_line)
            seen_format = True
            continue

        if stripped.startswith("Dialogue:"):
            body = raw_line.split(":", 1)[1].lstrip()
            parts = body.split(",", len(events_format) - 1)
            if len(parts) < len(events_format):
                extra_events.append((len(cues), raw_line))
                continue
            row = dict(zip(events_format, parts))
            start_ms = _parse_ass_time(row.get("Start", ""))
            end_ms = _parse_ass_time(row.get("End", ""))
            if start_ms is None or end_ms is None:
                extra_events.append((len(cues), raw_line))
                continue
            if end_ms < start_ms:
                end_ms = start_ms

            raw_payload = row.get("Text", "")
            style = row.get("Style", "Default").strip()
            clean = clean_subtitle_text(raw_payload, fmt)
            try:
                layer = int(row.get("Layer", row.get("Marked", "0")).strip() or "0")
            except ValueError:
                layer = 0

            extra_cols = {
                k: v
                for k, v in row.items()
                if k
                not in {
                    "Layer",
                    "Start",
                    "End",
                    "Style",
                    "Name",
                    "MarginL",
                    "MarginR",
                    "MarginV",
                    "Effect",
                    "Text",
                }
            }

            cues.append(
                SubtitleCue(
                    index=len(cues) + 1,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    orig_start_ms=start_ms,
                    orig_end_ms=end_ms,
                    text=clean,
                    raw_payload=raw_payload,
                    orig_raw_payload=raw_payload,
                    style=style,
                    layer=layer,
                    actor=row.get("Name", "").strip(),
                    margin_l=row.get("MarginL", "0").strip(),
                    margin_r=row.get("MarginR", "0").strip(),
                    margin_v=row.get("MarginV", "0").strip(),
                    effect=row.get("Effect", "").strip(),
                    event_type="Dialogue",
                    is_dialogue=classify_dialogue(clean, raw_payload, style, start_ms, end_ms),
                    ass_extra_fields=extra_cols,
                )
            )
        elif stripped:
            extra_events.append((len(cues), raw_line))

    return SubtitleDocument(
        format=fmt,
        encoding=encoding,
        newline=newline,
        cues=cues,
        header_lines=header_lines,
        ass_events_format=events_format,
        ass_extra_events=extra_events,
    )


def _scale_ass_tags(raw_payload: str, scale: float) -> str:
    """Proportionally scale relative timings inside ASS override tags when speed changes."""
    if abs(scale - 1.0) < 1e-4 or "{" not in raw_payload:
        return raw_payload

    def scale_tag_block(match: re.Match[str]) -> str:
        block = match.group(0)
        # \fad(t1,t2)
        block = re.sub(
            r"\\fad\(\s*(\d+)\s*,\s*(\d+)\s*\)",
            lambda m: f"\\fad({max(0, round(int(m.group(1)) * scale))},{max(0, round(int(m.group(2)) * scale))})",
            block,
        )
        # \t(t1,t2, ... )
        block = re.sub(
            r"\\t\(\s*(\d+)\s*,\s*(\d+)\s*,",
            lambda m: f"\\t({max(0, round(int(m.group(1)) * scale))},{max(0, round(int(m.group(2)) * scale))},",
            block,
        )
        # \move(x1,y1,x2,y2,t1,t2)
        block = re.sub(
            r"\\move\(([^,]+,[^,]+,[^,]+,[^,]+),\s*(\d+)\s*,\s*(\d+)\s*\)",
            lambda m: f"\\move({m.group(1)},{max(0, round(int(m.group(2)) * scale))},{max(0, round(int(m.group(3)) * scale))})",
            block,
        )
        # \k / \kf / \ko centiseconds
        block = re.sub(
            r"\\(k|kf|ko|K)(\d+)",
            lambda m: f"\\{m.group(1)}{max(1, round(int(m.group(2)) * scale))}",
            block,
        )
        return block

    return _ASS_TAG_RE.sub(scale_tag_block, raw_payload)


def apply_affine(
    doc: SubtitleDocument,
    scale: float,
    offset_ms: float,
    from_original: bool = True,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> None:
    if end_idx is None:
        end_idx = len(doc.cues)
    for cue in doc.cues[start_idx:end_idx]:
        base_s = cue.orig_start_ms if from_original else cue.start_ms
        base_e = cue.orig_end_ms if from_original else cue.end_ms
        dur = max(50, base_e - base_s)
        new_s = max(0, int(round(scale * base_s + offset_ms)))
        new_e = max(new_s + max(50, int(round(dur * scale))), int(round(scale * base_e + offset_ms)))
        cue.start_ms = new_s
        cue.end_ms = new_e
        if doc.format in ("ass", "ssa"):
            base_payload = cue.orig_raw_payload if from_original else cue.raw_payload
            cue.raw_payload = _scale_ass_tags(base_payload, scale)


def apply_segments(doc: SubtitleDocument, segments: Sequence[SyncSegment]) -> None:
    for seg in segments:
        apply_affine(
            doc,
            scale=seg.scale,
            offset_ms=seg.offset_ms,
            from_original=True,
            start_idx=max(0, seg.start_cue_idx),
            end_idx=min(len(doc.cues), seg.end_cue_idx),
        )


def apply_anchors(
    doc: SubtitleDocument,
    anchors: Sequence[AnchorPoint],
    mode: Literal["linear_fit", "piecewise"] = "linear_fit",
) -> tuple[float, float]:
    """Apply 1, 2, or N anchors to align all cues from original timestamps.

    Returns (effective_scale, effective_offset_ms) for diagnostics.
    """
    if not anchors:
        reset_to_original(doc)
        return 1.0, 0.0

    pts = sorted(anchors, key=lambda a: a.orig_ms)
    if len(pts) == 1:
        delta = pts[0].target_ms - pts[0].orig_ms
        apply_affine(doc, 1.0, float(delta), from_original=True)
        return 1.0, float(delta)

    if len(pts) == 2 or mode == "linear_fit":
        xs = [float(p.orig_ms) for p in pts]
        ys = [float(p.target_ms) for p in pts]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        if denom < 1e-6:
            delta = my - mx
            apply_affine(doc, 1.0, delta, from_original=True)
            return 1.0, delta
        scale = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
        scale = max(0.85, min(1.18, scale))
        offset = my - scale * mx
        apply_affine(doc, scale, offset, from_original=True)
        return scale, offset

    # Piecewise linear interpolation across ordered anchor points
    # Deduplicate points with identical orig_ms
    dedup: list[AnchorPoint] = []
    for p in pts:
        if dedup and abs(p.orig_ms - dedup[-1].orig_ms) < 50:
            dedup[-1] = p
        else:
            dedup.append(p)
    if len(dedup) < 2:
        delta = dedup[0].target_ms - dedup[0].orig_ms
        apply_affine(doc, 1.0, float(delta), from_original=True)
        return 1.0, float(delta)

    def map_point(t: int) -> tuple[int, float]:
        if t <= dedup[0].orig_ms:
            # Extrapolate with constant offset before first anchor to avoid negative collapse
            d = dedup[0].target_ms - dedup[0].orig_ms
            return max(0, int(round(t + d))), 1.0
        if t >= dedup[-1].orig_ms:
            d = dedup[-1].target_ms - dedup[-1].orig_ms
            return max(0, int(round(t + d))), 1.0
        for j in range(len(dedup) - 1):
            a0, a1 = dedup[j], dedup[j + 1]
            if a0.orig_ms <= t <= a1.orig_ms:
                span = max(1, a1.orig_ms - a0.orig_ms)
                local_scale = (a1.target_ms - a0.target_ms) / span
                local_scale = max(0.85, min(1.18, local_scale))
                mapped = a0.target_ms + local_scale * (t - a0.orig_ms)
                return max(0, int(round(mapped))), local_scale
        return t, 1.0

    for cue in doc.cues:
        new_s, local_scale = map_point(cue.orig_start_ms)
        dur = max(50, cue.orig_end_ms - cue.orig_start_ms)
        new_e, _ = map_point(cue.orig_end_ms)
        new_e = max(new_s + max(50, int(round(dur * local_scale))), new_e)
        cue.start_ms = new_s
        cue.end_ms = new_e
        if doc.format in ("ass", "ssa"):
            cue.raw_payload = _scale_ass_tags(cue.orig_raw_payload, local_scale)

    avg_scale = (dedup[-1].target_ms - dedup[0].target_ms) / max(1, dedup[-1].orig_ms - dedup[0].orig_ms)
    avg_offset = dedup[0].target_ms - avg_scale * dedup[0].orig_ms
    return avg_scale, avg_offset


def reset_to_original(doc: SubtitleDocument) -> None:
    for cue in doc.cues:
        cue.start_ms = cue.orig_start_ms
        cue.end_ms = cue.orig_end_ms
        cue.raw_payload = cue.orig_raw_payload


def fix_overlaps(doc: SubtitleDocument, min_gap_ms: int = 0, min_duration_ms: int = 200) -> int:
    """Fix overlapping same-style cues and enforce minimum duration. Returns count fixed."""
    fixed = 0
    for cue in doc.cues:
        if cue.start_ms < 0:
            cue.start_ms = 0
            fixed += 1
        if cue.end_ms < cue.start_ms + min_duration_ms:
            cue.end_ms = cue.start_ms + min_duration_ms
            fixed += 1

    # Only resolve overlaps among cues sharing the same style & sorted in time
    ordered = sorted(doc.cues, key=lambda c: (c.start_ms, c.end_ms))
    last_by_style: dict[str, SubtitleCue] = {}
    for cue in ordered:
        if not cue.is_dialogue:
            continue
        prev = last_by_style.get(cue.style)
        if prev is not None and prev.end_ms + min_gap_ms > cue.start_ms:
            # Trim previous cue end if it still leaves enough duration, else push cue start slightly
            target_prev_end = cue.start_ms - min_gap_ms
            if target_prev_end >= prev.start_ms + min_duration_ms:
                prev.end_ms = target_prev_end
            else:
                cue.start_ms = prev.end_ms + min_gap_ms
                if cue.end_ms < cue.start_ms + min_duration_ms:
                    cue.end_ms = cue.start_ms + min_duration_ms
            fixed += 1
        last_by_style[cue.style] = cue
    return fixed


def analyze_hygiene(doc: SubtitleDocument) -> dict[str, int]:
    overlaps = 0
    short_cues = 0
    negative = 0
    ordered = sorted((c for c in doc.cues if c.is_dialogue), key=lambda c: c.start_ms)
    last_by_style: dict[str, SubtitleCue] = {}
    for cue in ordered:
        if cue.start_ms < 0:
            negative += 1
        if cue.duration_ms < 150:
            short_cues += 1
        prev = last_by_style.get(cue.style)
        if prev is not None and prev.end_ms > cue.start_ms:
            overlaps += 1
        last_by_style[cue.style] = cue
    return {"overlaps": overlaps, "short_cues": short_cues, "negative": negative}


def render_subtitle_text(
    doc: SubtitleDocument,
    target_format: SubtitleFormat | None = None,
    preserve_tags: bool = True,
) -> str:
    fmt = target_format or doc.format
    nl = doc.newline or "\n"

    if fmt in ("ass", "ssa") and doc.format in ("ass", "ssa"):
        out_lines = list(doc.header_lines)
        if not out_lines:
            out_lines = [
                "[Script Info]",
                "ScriptType: v4.00+" if fmt == "ass" else "ScriptType: v4.00",
                "",
                "[Events]",
                f"Format: {', '.join(doc.ass_events_format)}",
            ]
        extra_by_idx: dict[int, list[str]] = {}
        for pos, line in doc.ass_extra_events:
            extra_by_idx.setdefault(pos, []).append(line)

        def build_dialogue_row(cue: SubtitleCue) -> str:
            vals: list[str] = []
            for col in doc.ass_events_format:
                if col == "Layer":
                    vals.append(str(cue.layer))
                elif col == "Marked":
                    vals.append(cue.ass_extra_fields.get("Marked", "Marked=0"))
                elif col == "Start":
                    vals.append(format_ass_time(cue.start_ms))
                elif col == "End":
                    vals.append(format_ass_time(cue.end_ms))
                elif col == "Style":
                    vals.append(cue.style)
                elif col == "Name":
                    vals.append(cue.actor)
                elif col == "MarginL":
                    vals.append(cue.margin_l)
                elif col == "MarginR":
                    vals.append(cue.margin_r)
                elif col == "MarginV":
                    vals.append(cue.margin_v)
                elif col == "Effect":
                    vals.append(cue.effect)
                elif col == "Text":
                    vals.append(cue.raw_payload if preserve_tags else cue.text.replace("\n", "\\N"))
                else:
                    vals.append(cue.ass_extra_fields.get(col, ""))
            return f"Dialogue: {','.join(vals)}"

        for idx, cue in enumerate(doc.cues):
            for extra in extra_by_idx.get(idx, []):
                out_lines.append(extra)
            out_lines.append(build_dialogue_row(cue))
        for extra in extra_by_idx.get(len(doc.cues), []):
            out_lines.append(extra)
        return nl.join(out_lines) + nl

    if fmt in ("ass", "ssa"):
        # Converting SRT/VTT -> ASS
        out_lines = [
            "[Script Info]",
            "ScriptType: v4.00+",
            "PlayResX: 1920",
            "PlayResY: 1080",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            "Style: Default,Noto Sans CJK TC,54,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2.2,1.2,2,20,20,36,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
        for cue in doc.cues:
            payload = cue.text.replace("\n", "\\N")
            out_lines.append(
                f"Dialogue: 0,{format_ass_time(cue.start_ms)},{format_ass_time(cue.end_ms)},Default,,0,0,0,,{payload}"
            )
        return nl.join(out_lines) + nl

    if fmt == "vtt":
        blocks = list(doc.vtt_header_blocks) if doc.vtt_header_blocks else ["WEBVTT"]
        out_blocks = [blocks[0]] + blocks[1:]
        for cue in doc.cues:
            parts: list[str] = []
            if cue.cue_id:
                parts.append(cue.cue_id)
            timing = f"{format_vtt_time(cue.start_ms)} --> {format_vtt_time(cue.end_ms)}"
            if cue.vtt_settings:
                timing = f"{timing} {cue.vtt_settings}"
            parts.append(timing)
            payload = cue.raw_payload if (preserve_tags and doc.format == "vtt") else cue.text
            parts.append(payload)
            out_blocks.append(nl.join(parts))
        return (nl + nl).join(out_blocks) + nl

    # Default: SRT
    entries: list[str] = []
    for i, cue in enumerate(doc.cues, start=1):
        payload = cue.raw_payload if (preserve_tags and doc.format == "srt") else cue.text
        entries.append(
            f"{i}{nl}{format_srt_time(cue.start_ms)} --> {format_srt_time(cue.end_ms)}{nl}{payload}"
        )
    return (nl + nl).join(entries) + nl


def export_subtitle_bytes(
    doc: SubtitleDocument,
    target_format: SubtitleFormat | None = None,
    encoding: str = "utf-8",
    preserve_tags: bool = True,
) -> bytes:
    rendered = render_subtitle_text(doc, target_format=target_format, preserve_tags=preserve_tags)
    enc = encoding.lower()
    if enc in ("utf-8-sig", "utf8-bom", "utf-8-bom"):
        return rendered.encode("utf-8-sig")
    if enc in ("utf-8", "utf8"):
        return rendered.encode("utf-8")
    if enc in ("big5", "cp950"):
        return rendered.encode("cp950", errors="replace")
    if enc in ("gb18030", "gbk"):
        return rendered.encode("gb18030", errors="replace")
    if enc in ("utf-16", "utf-16-le"):
        return b"\xff\xfe" + rendered.encode("utf-16-le")
    return rendered.encode(enc, errors="replace")
