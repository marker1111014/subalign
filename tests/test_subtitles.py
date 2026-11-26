from subalign.subtitles import (
    AnchorPoint,
    analyze_hygiene,
    apply_affine,
    apply_anchors,
    decode_subtitle_bytes,
    export_subtitle_bytes,
    fix_overlaps,
    parse_subtitle_bytes,
    parse_subtitle_text,
    render_subtitle_text,
    reset_to_original,
)


def test_encoding_detection_big5_vs_gbk_vs_utf16():
    trad = "1\r\n00:00:01,000 --> 00:00:03,500\r\n這是一段中文字幕，測試時間軸對齊與繁體中文編碼！\r\n\r\n2\r\n00:00:04,000 --> 00:00:06,200\r\n我們今天去看電影吧，不要遲到。\r\n"
    simp = "1\n00:00:01,000 --> 00:00:03,500\n这是一段中文字幕，测试时间轴对齐与简体中文编码！\n\n2\n00:00:04,000 --> 00:00:06,200\n我们今天去看电影吧，不要迟到。\n"

    text_big5, enc_big5 = decode_subtitle_bytes(trad.encode("cp950"))
    assert enc_big5 == "big5"
    assert "測試時間軸對齊" in text_big5

    text_gbk, enc_gbk = decode_subtitle_bytes(simp.encode("gb18030"))
    assert enc_gbk in ("gb18030", "gbk")
    assert "测试时间轴对齐" in text_gbk

    # BOM-less UTF-16 LE
    text_u16, enc_u16 = decode_subtitle_bytes(trad.encode("utf-16-le"))
    assert enc_u16 == "utf-16-le"
    assert "中文字幕" in text_u16

    # UTF-8 BOM
    text_bom, enc_bom = decode_subtitle_bytes(trad.encode("utf-8-sig"))
    assert enc_bom == "utf-8-sig"
    assert "繁體中文" in text_bom


def test_srt_parse_shift_and_roundtrip():
    raw = (
        "1\n00:00:10,250 --> 00:00:12,750\n第一句對話\nHello world\n\n"
        "2\n00:00:15.500 --> 00:00:17.800\n第二句對話\n\n"
    )
    doc = parse_subtitle_text(raw, filename="movie.srt")
    assert doc.format == "srt"
    assert len(doc.cues) == 2
    assert doc.cues[0].start_ms == 10250
    assert doc.cues[1].start_ms == 15500

    apply_affine(doc, 1.0, -2250)
    assert doc.cues[0].start_ms == 8000
    assert doc.cues[0].end_ms == 10500
    assert doc.cues[1].start_ms == 13250

    out = render_subtitle_text(doc)
    assert "00:00:08,000 --> 00:00:10,500" in out
    assert "第一句對話\nHello world" in out


def test_ass_lossless_roundtrip_and_tag_scaling():
    ass = """[Script Info]
ScriptType: v4.00+
Title: Test

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1
Style: OP,Noto Sans,40,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Comment: 0,0:00:00.00,0:00:05.00,Default,,0,0,0,,Editor comment keep verbatim
Dialogue: 0,0:01:00.00,0:01:04.00,Default,,0,0,0,,{\\fad(200,400)\\t(100,500,\\alpha&H00&)}你好，世界
Dialogue: 0,0:00:10.00,0:00:15.00,OP,,0,0,0,,{\\k50}主題曲歌詞
"""
    doc = parse_subtitle_text(ass, filename="sub.ass")
    assert doc.format == "ass"
    assert len(doc.cues) == 2
    assert doc.cues[0].is_dialogue is True
    assert doc.cues[1].is_dialogue is False  # OP style filtered from alignment signal
    assert "你好，世界" in doc.cues[0].text

    # Stretch by 2x + 1000ms
    apply_affine(doc, 2.0, 1000)
    assert doc.cues[0].start_ms == 121000
    assert doc.cues[0].end_ms == 129000
    assert "\\fad(400,800)" in doc.cues[0].raw_payload
    assert "\\t(200,1000," in doc.cues[0].raw_payload
    assert "\\k100" in doc.cues[1].raw_payload

    rendered = render_subtitle_text(doc)
    assert "Comment: 0,0:00:00.00,0:00:05.00,Default,,0,0,0,,Editor comment keep verbatim" in rendered
    assert "Dialogue: 0,0:02:01.00,0:02:09.00,Default" in rendered

    reset_to_original(doc)
    assert doc.cues[0].start_ms == 60000
    assert "\\fad(200,400)" in doc.cues[0].raw_payload


def test_anchors_linear_and_piecewise_and_vtt():
    vtt = "WEBVTT\n\nSTYLE\n::cue { color: white; }\n\ncue-1\n00:01:00.000 --> 00:01:02.000 align:middle\n開頭\n\ncue-2\n00:10:00.000 --> 00:10:02.000\n中段\n\ncue-3\n00:20:00.000 --> 00:20:02.000\n結尾\n"
    doc = parse_subtitle_text(vtt, filename="test.vtt")
    assert doc.format == "vtt"
    assert len(doc.cues) == 3

    # 3 anchors with a mid-movie jump (+10s at 10m, +20s at 20m, +2s at 1m)
    anchors = [
        AnchorPoint(orig_ms=60_000, target_ms=62_000),
        AnchorPoint(orig_ms=600_000, target_ms=610_000),
        AnchorPoint(orig_ms=1_200_000, target_ms=1_220_000),
    ]
    apply_anchors(doc, anchors, mode="piecewise")
    assert doc.cues[0].start_ms == 62_000
    assert doc.cues[1].start_ms == 610_000
    assert doc.cues[2].start_ms == 1_220_000

    out_vtt = render_subtitle_text(doc)
    assert "WEBVTT" in out_vtt
    assert "cue-1" in out_vtt
    assert "align:middle" in out_vtt


def test_overlap_hygiene_and_bom_export():
    srt = "1\n00:00:01,000 --> 00:00:04,000\nA\n\n2\n00:00:03,500 --> 00:00:05,000\nB\n"
    doc = parse_subtitle_bytes(srt.encode("utf-8"), filename="a.srt")
    assert analyze_hygiene(doc)["overlaps"] == 1
    fixed = fix_overlaps(doc, min_gap_ms=50)
    assert fixed >= 1
    assert doc.cues[0].end_ms <= doc.cues[1].start_ms - 50

    bom_bytes = export_subtitle_bytes(doc, encoding="utf-8-sig")
    assert bom_bytes.startswith(b"\xef\xbb\xbf")
