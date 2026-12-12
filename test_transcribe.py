from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
from google.cloud.speech_v2.types import cloud_speech as speech

import high_accuracy_transcribe as h


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prefix = self.root / "result"
        self.audio = self.root / "synthetic.wav"
        h.write_wav(self.audio, np.linspace(-1, 1, 2 * h.SAMPLE_RATE, dtype=np.float32))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.post = self.enterContext(patch("urllib.request.urlopen"))
        self.enterContext(patch.object(h, "load_deepgram_api_key", return_value="mock"))
        self.enterContext(patch.object(h, "load_gemini_api_key", return_value="mock"))

    def responses(self, *payloads: object) -> None:
        self.post.side_effect = [io.BytesIO(json.dumps(p).encode()) for p in payloads]

    def run_cli(self, command: str, *options: str) -> None:
        argv = [command, *options]
        if command not in ("make-samples", "report"):
            argv.extend(["--output-prefix", str(self.prefix)])
        args = h.build_parser().parse_args(argv)
        args.func(args)

    def samples(self, starts: str = "0:01") -> list[str]:
        source = ["--audio", str(self.audio), "--outdir", str(self.root)]
        self.run_cli("make-samples", *source, "--sample-seconds", "1", "--sample-starts", starts)
        return ["--samples-dir", str(self.root)]

    def read(self, suffix: str) -> str:
        return self.prefix.with_suffix(suffix).read_text(encoding="utf-8")

    def test_clock_carries_to_minutes_and_hours(self) -> None:
        self.assertEqual(h.fmt_ts(59.9999, ","), "00:01:00,000")
        self.assertEqual(h.fmt_ts(3599.9999), "01:00:00.000")
        self.assertEqual(h.fmt_ts(-1), "00:00:00.000")
        self.assertEqual(h.parse_time("1:02:03.5"), 3723.5)

    def test_invalid_lengths_rejected_before_processing(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            for value in ("-1", "0", "0.000001", "nan", "inf"):
                for argv in (
                    ["make-samples", "--sample-seconds"],
                    ["openai", "--output-prefix", "out", "--chunk-seconds"],
                ):
                    with self.subTest(value=value, option=argv[-1]), self.assertRaises(SystemExit):
                        h.build_parser().parse_args([*argv, value])

    def test_quiet_boundary_respects_wav_limit_and_covers_every_sample(self) -> None:
        audio = np.ones(90 * h.SAMPLE_RATE, dtype=np.float32)
        audio[75 * h.SAMPLE_RATE :] = 0
        for limit, expected in ((70, 70), (80, 75)):
            specs = h.chunk_specs(
                audio, chunk_seconds=70, quiet_boundaries=True, max_bytes=44 + 2 * limit * h.SAMPLE_RATE
            )
            self.assertEqual([(s["start"], s["end"]) for s in specs], [(0, expected), (expected, 90)])
            self.assertEqual(specs[0]["end_sample"], specs[1]["start_sample"])
        for seconds, cap in ((0, 100), (-1, 100), (1, 45)):
            with self.assertRaises(ValueError):
                h.chunk_specs(audio, chunk_seconds=seconds, quiet_boundaries=False, max_bytes=cap)

    def test_report_accepts_chunks_but_rejects_unrelated_json(self) -> None:
        source = self.root / "legacy.json"
        output = self.root / "summary.md"
        args = ("report", "--jsons", str(source), "--output", str(output))
        chunk = {"start": 0, "end": 1, "text": "出生率と死亡率"}
        source.write_text(json.dumps({"chunks": [chunk]}), encoding="utf-8")
        self.run_cli(*args)
        summary = output.read_text(encoding="utf-8")
        self.assertIn("- 出生率: 1", summary)
        source.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_cli(*args)
        self.assertEqual(output.read_text(encoding="utf-8"), summary)

    def test_openai_full_audio_context_postprocessing_and_report(self) -> None:
        self.responses(
            {"text": "raw"},
            {"choices": [{"message": {"content": "人口転換"}}]},
            {"text": "raw"},
            {"choices": [{"message": {"content": "特命"}}]},
        )
        source = ["--input-mode", "full", "--audio", str(self.audio), "--chunk-seconds", "1"]
        flags = ["--postprocess", "--use-previous-context", "--no-quiet-boundaries"]
        with patch("os.getenv", return_value="mock"):
            self.run_cli("openai", *source, *flags, "--prompt", "test")
        self.assertIn("直前の書き起こし文脈:\n人口転換".encode(), self.post.call_args_list[2].args[0].data)
        result = json.loads(self.read(".json"))
        self.assertEqual([c["raw_text"] for c in result["chunks"]], ["raw", "raw"])
        self.assertEqual([s["text"] for s in result["segments"]], ["人口転換", "特命"])
        for chunk in result["chunks"]:
            with wave.open(chunk["path"]) as wav:
                self.assertEqual(
                    (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()),
                    (16000, 1, 2, 16000),
                )
        self.assertIn("[00:00:01.000 - 00:00:02.000] 特命", self.read(".txt"))
        self.assertEqual(
            self.read(".srt"),
            "1\n00:00:00,000 --> 00:00:01,000\n人口転換\n\n2\n00:00:01,000 --> 00:00:02,000\n特命\n\n",
        )
        self.run_cli(
            "report", "--jsons", str(self.root / "result.json"), "--output", str(self.root / "result.md")
        )
        self.assertIn("- 人口転換: 1", self.read(".md"))
        self.assertIn("- 特命: 1", self.read(".md"))

    def test_deepgram_words_and_chunk_fallback(self) -> None:
        options = self.samples("0,1")
        words = [
            {"word": "語", "start": 0.1, "end": 0.3},
            {"punctuated_word": "句。", "start": 0.3, "end": 0.5},
            {"word": "次", "start": 0.6, "end": 0.9},
        ]
        self.responses(
            {"results": {"channels": [{"alternatives": [{"transcript": "前"}]}]}},
            {"results": {"channels": [{"alternatives": [{"words": words, "transcript": "語句。次"}]}]}},
        )
        terms = ["--no-default-keyterms", "--keyterm", "語", "--keyterm", "句"]
        self.run_cli("deepgram", *options, *terms, "--no-punctuate")
        query = parse_qs(urlsplit(self.post.call_args.args[0].full_url).query)
        self.assertEqual(query["keyterm"], ["語", "句"])
        self.assertEqual(query["punctuate"], ["false"])
        result = json.loads(self.read(".json"))
        self.assertEqual(
            result["segments"],
            [
                {"start": 0, "end": 1, "text": "前"},
                {"start": 1.1, "end": 1.5, "text": "語句。"},
                {"start": 1.6, "end": 1.9, "text": "次"},
            ],
        )
        self.assertEqual([c["timestamp_source"] for c in result["chunks"]], ["chunk", "word"])

    def test_invalid_response_does_not_publish_partial_outputs(self) -> None:
        options = self.samples("0,1")
        self.responses({"results": {"channels": [{"alternatives": [{"transcript": "ok"}]}]}}, {})
        with self.assertRaises(RuntimeError):
            self.run_cli("deepgram", *options)
        self.assertFalse(any(self.root.glob("result.*")))

    def test_gemini_strips_wrapping_and_keeps_context(self) -> None:
        options = self.samples("0,1")
        parts = [{"text": "```txt\n文字起こし: 本文\n```"}]
        response = {"candidates": [{"content": {"parts": parts}}]}
        self.responses(response, response)
        self.run_cli("gemini", *options, "--use-previous-context", "--prompt", "test")
        self.assertIn("本文".encode(), self.post.call_args.args[0].data)
        self.assertEqual([c["text"] for c in json.loads(self.read(".json"))["chunks"]], ["本文", "本文"])

    def test_whisper_single_and_batch_keep_absolute_times(self) -> None:
        options = self.samples()
        with (
            patch("faster_whisper.WhisperModel") as model,
            patch("faster_whisper.BatchedInferencePipeline") as batch,
        ):
            for size, cls in ((1, model), (2, batch)):
                recognize = cls.return_value.transcribe
                recognize.return_value = (
                    [SimpleNamespace(start=0.1, end=0.4, text=" 文 ")],
                    SimpleNamespace(language="ja", language_probability=1),
                )
                self.run_cli("local", *options, "--batch-size", str(size))
                self.assertEqual(recognize.call_args.kwargs.get("batch_size", 1), size)
                self.assertEqual(
                    json.loads(self.read(".json"))["segments"], [{"start": 1.1, "end": 1.4, "text": "文"}]
                )

    def test_google_inline_legacy_and_file_error(self) -> None:
        options = self.samples()
        uri = "gs://bucket/high_accuracy_transcribe/01_beginning_00-00-01.000.wav"
        transcript = {
            "results": [
                {"alternatives": [{"transcript": "本文"}], "result_end_offset": dt.timedelta(seconds=0.5)}
            ]
        }
        with patch("google.cloud.storage.Client"), patch("google.cloud.speech_v2.SpeechClient") as client:
            batch = client.return_value.batch_recognize

            def recognize(file_result: speech.BatchRecognizeFileResult) -> None:
                batch.return_value.result.return_value = speech.BatchRecognizeResponse(
                    results={uri: file_result}
                )
                self.run_cli(
                    "google", *options, "--project", "project", "--bucket", "bucket", "--dynamic-batch"
                )

            for response in (
                speech.BatchRecognizeFileResult(transcript=transcript),
                speech.BatchRecognizeFileResult(inline_result={"transcript": transcript}),
            ):
                with self.subTest(field=str(response)[:10]):
                    recognize(response)
                    self.assertEqual(
                        json.loads(self.read(".json"))["segments"], [{"start": 1, "end": 1.5, "text": "本文"}]
                    )
                    self.assertEqual(batch.call_args.kwargs["request"].processing_strategy, 1)
            recognize(
                speech.BatchRecognizeFileResult(
                    inline_result={
                        "transcript": {"results": [{"alternatives": [{"transcript": "時刻なし"}]}]}
                    }
                )
            )
            self.assertEqual(
                json.loads(self.read(".json"))["segments"], [{"start": 1, "end": 2, "text": "時刻なし"}]
            )
            before = self.read(".json")
            for failed in (
                speech.BatchRecognizeFileResult(error={"code": 3}),
                speech.BatchRecognizeFileResult(),
            ):
                with self.assertRaises(RuntimeError):
                    recognize(failed)
                self.assertEqual(self.read(".json"), before)
