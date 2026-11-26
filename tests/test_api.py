import time
from pathlib import Path

from fastapi.testclient import TestClient

from subalign.app import create_app
from tests.test_media import _build_test_mkv


def test_full_api_workflow(tmp_path: Path):
    mkv_path = tmp_path / "demo_movie.mkv"
    intervals = _build_test_mkv(mkv_path)

    # Create Big5 out-of-sync Chinese subtitle (+1600ms too late)
    srt_lines = []
    for i, (s, e) in enumerate(intervals, start=1):
        ss, sm = divmod(s + 1600, 1000)
        es, em = divmod(e + 1600, 1000)
        srt_lines.append(
            f"{i}\r\n00:00:{ss:02d},{sm:03d} --> 00:00:{es:02d},{em:03d}\r\n第 {i} 句繁體中文字幕測試\r\n"
        )
    sub_path = tmp_path / "demo_movie.zh.srt"
    sub_path.write_bytes("\r\n".join(srt_lines).encode("cp950"))

    app = create_app()
    with TestClient(app) as client:
        caps = client.get("/api/capabilities")
        assert caps.status_code == 200
        assert "fps_presets" in caps.json()

        # FS roots & listing
        roots = client.get("/api/fs/roots").json()
        assert len(roots["roots"]) >= 1
        listed = client.get("/api/fs/list", params={"path": str(tmp_path)}).json()
        names = {f["name"] for f in listed["files"]}
        assert "demo_movie.mkv" in names
        assert "demo_movie.zh.srt" in names

        # Open media
        m_resp = client.post("/api/media/open", json={"path": str(mkv_path)})
        assert m_resp.status_code == 200
        m_data = m_resp.json()
        assert m_data["media"]["filename"] == "demo_movie.mkv"
        assert len(m_data["sibling_subtitles"]) == 1

        # Open subtitle (Big5 auto-detected)
        s_resp = client.post("/api/subtitle/open", json={"path": str(sub_path)})
        assert s_resp.status_code == 200
        s_data = s_resp.json()
        assert s_data["encoding"] == "big5"
        assert s_data["cue_count"] == 5

        # Run model-free audio VAD alignment
        start_resp = client.post(
            "/api/align/start",
            json={"engine": "audio_vad", "audio_index": 0, "detect_fps": False, "detect_cuts": False},
        )
        assert start_resp.status_code == 200

        final_status = None
        for _ in range(50):
            st = client.get("/api/align/status").json()
            if not st["job"]["running"]:
                final_status = st
                break
            time.sleep(0.05)

        assert final_status is not None
        assert final_status["job"]["error"] is None
        aligned_start_0 = final_status["subtitle"]["cues"][0]["start_ms"]
        assert abs(aligned_start_0 - intervals[0][0]) <= 120

        # Waveform endpoint
        wf = client.get("/api/waveform", params={"start_ms": 0, "end_ms": 10000, "width_px": 200}).json()
        assert len(wf["maxs"]) == 200
        assert wf["cached_full"] is True

        # Preview WAV & MP4 endpoints
        wav = client.get("/api/preview/wav", params={"start_ms": 1000, "duration_ms": 3000})
        assert wav.status_code == 200
        assert wav.content[:4] == b"RIFF"
        assert "X-Clip-Start-Ms" in wav.headers

        mp4 = client.get("/api/preview/mp4", params={"start_ms": 1000, "duration_ms": 3000})
        assert mp4.status_code == 200
        assert b"ftyp" in mp4.content[:64]

        # Manual nudge, undo, redo, anchors
        nudged = client.post("/api/edit/nudge", json={"delta_ms": 200, "start_cue_idx": 0}).json()
        assert nudged["cues"][0]["start_ms"] == aligned_start_0 + 200

        undone = client.post("/api/edit/undo").json()
        assert undone["cues"][0]["start_ms"] == aligned_start_0

        redone = client.post("/api/edit/redo").json()
        assert redone["cues"][0]["start_ms"] == aligned_start_0 + 200

        # Align via embedded reference track
        ref_start = client.post(
            "/api/align/start",
            json={"engine": "reference", "ref_sub_index": 0, "detect_fps": False, "detect_cuts": False},
        )
        assert ref_start.status_code == 200
        for _ in range(50):
            st = client.get("/api/align/status").json()
            if not st["job"]["running"]:
                final_status = st
                break
            time.sleep(0.05)
        assert abs(final_status["subtitle"]["cues"][0]["start_ms"] - intervals[0][0]) <= 30

        # Export save with UTF-8-BOM and backup check
        out_path = tmp_path / "demo_movie.synced.srt"
        out_path.write_text("old", encoding="utf-8")
        exp = client.post(
            "/api/export/save",
            json={"target_format": "original", "encoding": "utf-8-sig", "save_path": str(out_path), "create_backup": True},
        )
        assert exp.status_code == 200
        assert out_path.read_bytes().startswith(b"\xef\xbb\xbf")
        assert (tmp_path / "demo_movie.synced.srt.bak").exists()

        dl = client.post(
            "/api/export/download",
            json={"target_format": "ass", "encoding": "utf-8", "preserve_tags": True},
        )
        assert dl.status_code == 200
        assert b"[Script Info]" in dl.content
