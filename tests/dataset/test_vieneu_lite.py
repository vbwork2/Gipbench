"""Unit tests for VieNeu-TTS-lite HTTP client, clipping guard, 8 kHz bandlimit, and synth.py integration."""

import array
import http.server
import json
import math
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from gipbench.core.manifest import read_jsonl, write_jsonl
from gipbench.core.paths import REPO
from gipbench.dataset.synth.backends import make_backend
from gipbench.dataset.synth.vieneu_lite import (
    VieNeuLiteClient,
    apply_bandlimit_8k,
    compute_clip_frac,
    pcm16_bytes_to_floats,
)


def _pcm16_sine(seconds: float = 1.2, sr: int = 48000, amp: float = 0.5, freq: float = 220.0) -> bytes:
    n = int(seconds * sr)
    vals = [int(round(max(-1.0, min(1.0, amp * math.sin(2 * math.pi * freq * i / sr))) * 32767)) for i in range(n)]
    arr = array.array("h", vals)
    if sys.byteorder == "big":
        arr.byteswap()
    return arr.tobytes()


class _MockServer(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/v1/voices":
            body = json.dumps({"voices": ["v1", "v2", "v3"]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path != "/v1/audio/speech":
            self.send_response(404)
            self.end_headers()
            return
        n = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(n).decode("utf-8"))
        text = payload.get("input", "")
        amp = 1.5 if "CLIPME" in text else 0.45
        raw = _pcm16_sine(seconds=1.2, sr=48000, amp=amp)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format, *args):  # noqa: A002
        return


class TestVieNeuLite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockServer)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def test_pcm_decode_clip_and_bandlimit(self):
        raw = _pcm16_sine(0.2, sr=16000, amp=0.5)
        floats = pcm16_bytes_to_floats(raw)
        self.assertEqual(len(floats), 3200)
        self.assertLess(compute_clip_frac(floats), 1e-6)
        clipped = [1.0 if i % 2 == 0 else -1.0 for i in range(100)]
        self.assertEqual(compute_clip_frac(clipped), 1.0)
        bl = apply_bandlimit_8k(floats, sr=16000)
        self.assertEqual(len(bl), len(floats))

    def test_client_health_synthesis_clipping_and_concurrency(self):
        client = VieNeuLiteClient(
            base_url=f"http://127.0.0.1:{self.port}",
            sample_rate=48000,
            max_retries=1,
            max_clip_frac=0.001,
        )
        self.assertEqual(client.health()["status"], "ok")
        self.assertEqual(client.voices(), ["v1", "v2", "v3"])
        samples, sr, stats = client.synthesize_samples("xin chào mọi người", voice="v1", seed=42)
        self.assertEqual(sr, 48000)
        self.assertEqual(len(samples), int(1.2 * 48000))
        self.assertEqual(stats["attempts"], 1)

        with self.assertRaises(RuntimeError):
            client.synthesize_samples("câu bị CLIPME", voice="v1", seed=0)

        with tempfile.TemporaryDirectory() as td:
            items = [
                ("xin chào một", "v1", str(Path(td) / "a.wav"), 1),
                ("câu CLIPME lỗi", "v1", str(Path(td) / "b.wav"), 2),
                ("xin chào hai", "v2", str(Path(td) / "c.wav"), 3),
            ]
            res = client.synthesize_batch_concurrent(items, max_workers=2)
            self.assertTrue(res[0]["ok"] and Path(td, "a.wav").is_file())
            self.assertFalse(res[1]["ok"])
            self.assertTrue(res[2]["ok"] and Path(td, "c.wav").is_file())

    def test_make_backend_and_synth_cli_concurrent_clip_bandlimit(self):
        b = make_backend("vieneu_lite", opts={"base_url": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(b.name, "vieneu_lite")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            voices = d / "voices.tsv"
            voices.write_text(
                "voice\tbackend_voice\tref_audio\tgender\tregion\n"
                "v1\tv1\t\tf\tnorth\n"
                "v2\tv2\t\tm\tcentral\n"
                "v3\tv3\t\tf\tsouth\n",
                encoding="utf-8",
            )
            script = d / "script.jsonl"
            rows = [
                {
                    "id": f"tts_{i}",
                    "text_tagged": f"câu số {i} dùng <en>api</en>" if i != 1 else "câu CLIPME lỗi",
                    "tts_text": f"câu số {i} dùng ây pi ai" if i != 1 else "câu CLIPME lỗi",
                    "terms": ["api"],
                    "readings": [{"term": "api", "reading": "ây pi ai", "viet_level": "native"}],
                    "domain": "tech",
                }
                for i in range(4)
            ]
            write_jsonl(script, rows)
            out_dir = d / "out"
            cmd = [
                sys.executable,
                "-m",
                "gipbench.dataset.synth.synth",
                "--script",
                str(script),
                "--voices",
                str(voices),
                "--backend",
                "vieneu_lite",
                "--backend-opt",
                f"base_url=http://127.0.0.1:{self.port}",
                "--backend-opt",
                "max_clip_frac=0",
                "--out-dir",
                str(out_dir),
                "--min-voices-per-term",
                "1",
                "--max-voice-share",
                "0.5",
                "--max-clip-frac",
                "0.001",
                "--workers",
                "2",
                "--bandlimit-prob",
                "0.5",
                "--seed",
                "0",
            ]
            r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            got = read_jsonl(str(out_dir / "train_tts_raw.jsonl"))
            self.assertEqual([x["id"] for x in got], ["tts_0", "tts_2", "tts_3"])
            errs = read_jsonl(str(out_dir / "synth_errors.jsonl"))
            self.assertEqual([x["id"] for x in errs], ["tts_1"])
            channels = {x["channel"] for x in got}
            self.assertTrue(channels <= {"wideband", "narrowband_8k_sim"})


if __name__ == "__main__":
    unittest.main()
