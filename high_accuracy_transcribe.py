from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    Audio = NDArray[np.float32]


class Span(TypedDict):
    start: float
    end: float


class AudioInput(Span):
    name: str
    path: Path


class ChunkSpec(Span):
    name: str
    start_sample: int
    end_sample: int


class Segment(Span):
    text: str


class Transcript(TypedDict):
    text: str
    timestamp_source: Literal["chunk", "word", "segment", "google_result"]
    segments: NotRequired[list[Segment]]
    raw_text: NotRequired[str]
    raw_response: NotRequired[dict[str, Any]]
    gcs_uri: NotRequired[str]
    language: NotRequired[str | None]
    language_probability: NotRequired[float | None]


DEFAULT_AUDIO = (
    Path.home()
    / "Desktop"
    / "人口経済学"
    / "授業資料"
    / "5:21_第6回_人口経済学"
    / "5:21_第6回_人口経済学.mp3"
)
DEFAULT_OUTPUT_DIR = Path("high_accuracy_runs")
SAMPLE_RATE = 16_000
OPENAI_MAX_UPLOAD_BYTES = 24_000_000

DEFAULT_TERMS = [
    "人口経済学",
    "人口転換",
    "出生率",
    "死亡率",
    "少子化",
    "高齢化",
    "移民",
    "移民余剰",
    "労働供給",
    "労働需要",
    "賃金",
    "所得税",
    "消費税",
    "助成金",
    "人的資本",
    "外部性",
    "大学進学",
    "匿名",
    "加点",
    "提出率",
    "中間アンケート",
    "ホームワーク",
]

DEFAULT_PROMPT = (
    "これは日本語の大学講義「人口経済学」の書き起こしです。"
    "話者は主に教員1名です。内容を要約せず、聞こえた発話を忠実に文字起こししてください。"
    "専門語・固有語の候補: "
    + "、".join(DEFAULT_TERMS)
    + "。図のラベルとして A, B, C, D, E, F, AFDB, BDC などが出る場合があります。"
    "既知の誤認識を避けてください: 匿名を特命としない、加点を確認としない、"
    "提出率を停止成立としない。"
)

DEFAULT_GEMINI_KEY_PDF = Path.home() / "Desktop" / "gemini_api.pdf"
DEFAULT_DEEPGRAM_KEY_FILE = Path.home() / "Desktop" / "Deepgram-apy-key.txt"
POSTPROCESS_SYSTEM_PROMPT = """\
あなたは日本語の大学講義書き起こしを校正する専門家です。
音声認識の結果だけを根拠に、誤字、句読点、表記ゆれ、明らかな専門語の誤変換を修正してください。
内容の要約、削除、補足、言い換えは禁止です。
聞き取れていない箇所を想像で埋めないでください。
出力は校正後の本文だけにしてください。
"""


def fmt_ts(seconds: float, sep: str = ".") -> str:
    total_ms = round(max(0.0, seconds) * 1000)
    seconds_whole, ms = divmod(total_ms, 1000)
    minutes, s = divmod(seconds_whole, 60)
    h, m = divmod(minutes, 60)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def parse_time(value: str | float | int) -> float:
    parts = str(value).strip().split(":")
    if len(parts) > 3:
        raise ValueError(f"Invalid timestamp: {value}")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    if not math.isfinite(seconds):
        raise ValueError(f"Invalid timestamp: {value}")
    return seconds


def audio_seconds(value: str | float) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 1 / SAMPLE_RATE:
        raise ValueError("Duration must span at least one audio sample")
    return seconds


def decode_audio_16k(path: Path) -> Audio:
    import numpy as np
    from faster_whisper.audio import decode_audio  # type: ignore[import-untyped]

    return np.asarray(decode_audio(str(path), sampling_rate=SAMPLE_RATE), dtype=np.float32)


def write_wav(path: Path, audio: Audio, sample_rate: int = SAMPLE_RATE) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm16.tobytes())


def find_quiet_boundary(
    audio: Audio,
    target_sample: int,
    *,
    search_radius_seconds: float = 15.0,
    frame_ms: float = 50.0,
) -> int:
    import numpy as np

    radius = int(search_radius_seconds * SAMPLE_RATE)
    frame = max(1, int(frame_ms * SAMPLE_RATE / 1000))
    lo = max(frame, target_sample - radius)
    hi = min(len(audio) - frame, target_sample + radius)
    if hi <= lo:
        return max(0, min(len(audio), target_sample))

    # Keep the same frame starts as range(lo, hi, frame), including the last full frame.
    count = (hi - lo + frame - 1) // frame
    frames = audio[lo : lo + count * frame].reshape(count, frame)
    return lo + int(np.abs(frames).mean(axis=1).argmin()) * frame


def chunk_specs(
    audio: Audio,
    *,
    chunk_seconds: float,
    quiet_boundaries: bool,
    max_bytes: int = OPENAI_MAX_UPLOAD_BYTES,
) -> list[ChunkSpec]:
    max_samples = (max_bytes - 44) // 2  # WAV header and 16-bit mono PCM
    if max_samples < 1:
        raise ValueError("WAV byte limit cannot hold a single sample")
    step = int(min(audio_seconds(chunk_seconds), max_samples / SAMPLE_RATE) * SAMPLE_RATE)
    specs: list[ChunkSpec] = []
    start = 0
    while start < len(audio):
        end = min(start + step, len(audio))
        if quiet_boundaries and end < len(audio):
            boundary = find_quiet_boundary(audio, end)
            if boundary > start + 60 * SAMPLE_RATE:
                end = min(boundary, start + max_samples)
        specs.append(
            {
                "name": f"chunk_{len(specs) + 1:03d}",
                "start": start / SAMPLE_RATE,
                "end": end / SAMPLE_RATE,
                "start_sample": start,
                "end_sample": end,
            }
        )
        start = end
    return specs


def write_sample_set(args: argparse.Namespace) -> None:
    audio = decode_audio_16k(args.audio)
    duration = len(audio) / SAMPLE_RATE
    sample_seconds = args.sample_seconds

    if args.sample_starts:
        starts = [parse_time(x) for x in args.sample_starts.split(",")]
    else:
        starts = [
            0.0,
            max(0.0, (duration - sample_seconds) * 0.45),
            max(0.0, duration - sample_seconds),
        ]
    names = ["beginning", "middle", "ending"]
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "audio": str(args.audio),
        "duration": duration,
        "sample_seconds": sample_seconds,
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "samples": [],
    }

    for i, start in enumerate(starts):
        start = max(0.0, min(start, max(0.0, duration - 1)))
        end = min(duration, start + sample_seconds)
        name = names[i] if i < len(names) else f"sample_{i + 1}"
        wav_path = outdir / f"{i + 1:02d}_{name}_{fmt_ts(start).replace(':', '-')}.wav"
        write_wav(wav_path, audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)])
        manifest["samples"].append({"name": name, "start": start, "end": end, "path": str(wav_path)})
        print(f"Wrote {wav_path} ({fmt_ts(start)}-{fmt_ts(end)})")

    with (outdir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Wrote {outdir / 'manifest.json'}")


def audio_inputs(args: argparse.Namespace) -> list[AudioInput]:
    if args.input_mode == "samples":
        manifest = json.loads((args.samples_dir / "manifest.json").read_text(encoding="utf-8"))
        return [
            AudioInput(name=s["name"], path=Path(s["path"]), start=float(s["start"]), end=float(s["end"]))
            for s in manifest["samples"]
        ]

    audio = decode_audio_16k(args.audio)
    specs = chunk_specs(
        audio,
        chunk_seconds=args.chunk_seconds,
        quiet_boundaries=not args.no_quiet_boundaries,
    )
    prefix: Path = args.output_prefix
    chunks_dir = prefix.parent / f"{prefix.name}_work" / "chunks"
    inputs: list[AudioInput] = []
    for spec in specs:
        wav_path = chunks_dir / f"{spec['name']}_{fmt_ts(spec['start']).replace(':', '-')}.wav"
        write_wav(wav_path, audio[spec["start_sample"] : spec["end_sample"]])
        inputs.append(AudioInput(name=spec["name"], path=wav_path, start=spec["start"], end=spec["end"]))
    return inputs


def post(
    provider: str, url: str, body: bytes | dict[str, Any], headers: dict[str, str], timeout: int = 600
) -> dict[str, Any]:
    if isinstance(body, dict):
        headers["Content-Type"] = "application/json"
        body = json.dumps(body, ensure_ascii=False).encode()
    request = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{provider} API request failed: HTTP {exc.code}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"{provider} returned an invalid JSON response")
    return data


def load_gemini_api_key(pdf_path: Path | None) -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key:
        return key.strip()
    if pdf_path and pdf_path.exists():
        key_prefix = b"AI" + b"za"
        matches: list[bytes] = re.findall(key_prefix + rb"[0-9A-Za-z_-]{20,}", pdf_path.read_bytes())
        if matches:
            return matches[0].decode("ascii")
    raise SystemExit("Gemini API key not found. Set GEMINI_API_KEY or pass --api-key-pdf.")


def load_deepgram_api_key(key_path: Path | None) -> str:
    key = os.getenv("DEEPGRAM_API_KEY")
    if key:
        return key.strip()
    env_key_path = os.getenv("DEEPGRAM_API_KEY_FILE")
    if env_key_path:
        key_path = Path(env_key_path).expanduser()
    if key_path and key_path.exists():
        for line in key_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                return line
    raise SystemExit("Deepgram API key not found. Set DEEPGRAM_API_KEY or pass --api-key-file.")


def deepgram_transcribe_file(
    path: Path,
    *,
    api_key: str,
    model: str,
    language: str,
    smart_format: bool,
    punctuate: bool,
    keyterms: list[str],
) -> dict[str, Any]:
    params = [
        ("model", model),
        ("language", language),
        ("smart_format", str(smart_format).lower()),
        ("punctuate", str(punctuate).lower()),
    ]
    params.extend(("keyterm", term) for term in keyterms if term.strip())
    url = "https://api.deepgram.com/v1/listen?" + urllib.parse.urlencode(params)
    return post(
        "Deepgram",
        url,
        path.read_bytes(),
        {"Authorization": f"Token {api_key}", "Content-Type": "audio/wav"},
        timeout=900,
    )


def deepgram_extract_alternative(data: dict[str, Any]) -> dict[str, Any]:
    channels = data.get("results", {}).get("channels") or []
    if not channels or not channels[0].get("alternatives"):
        raise RuntimeError("Deepgram returned no alternatives")
    alternative: dict[str, Any] = channels[0]["alternatives"][0]
    return alternative


def segments_from_deepgram_words(
    words: list[dict[str, Any]],
    *,
    chunk_start: float,
    chunk_end: float,
    fallback_text: str,
    joiner: str = " ",
    max_segment_seconds: float = 20.0,
) -> list[Segment]:
    segments: list[Segment] = []
    tokens: list[str] = []
    start = end = chunk_start
    length = 0
    for word in words:
        token = str(word.get("punctuated_word") or word.get("word") or "").strip()
        if not token:
            continue
        if not tokens:
            start = chunk_start + float(word.get("start") or 0.0)
        end = max(end, chunk_start + float(word.get("end") or word.get("start") or 0.0))
        tokens.append(token)
        length += len(token)
        if (
            token.endswith((".", "?", "!", "。", "？", "！"))
            or end - start >= max_segment_seconds
            or length >= 140
        ):
            segments.append(Segment(start=start, end=max(end, start + 0.1), text=joiner.join(tokens)))
            tokens.clear()
            length = 0

    if tokens:
        segments.append(Segment(start=start, end=max(end, start + 0.1), text=joiner.join(tokens)))
    if not segments and fallback_text.strip():
        segments.append(Segment(start=chunk_start, end=chunk_end, text=fallback_text.strip()))
    return segments


def gemini_generate_audio_text(
    path: Path,
    *,
    api_key: str,
    model: str,
    prompt: str,
) -> str:
    audio_b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    full_prompt = prompt + (
        "\n\n上の条件に従って、この音声を日本語で忠実に全文書き起こししてください。"
        "要約、箇条書き、解説はしないでください。"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": full_prompt},
                    {"inline_data": {"mime_type": "audio/wav", "data": audio_b64}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0},
    }
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/" + model + ":generateContent?key=" + api_key
    )
    data = post("Gemini", url, payload, {})
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini API returned no candidates")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "\n".join(part.get("text", "") for part in parts).strip()
    return strip_transcript_wrapping(text)


def strip_transcript_wrapping(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    labels = [
        "文字起こし:",
        "書き起こし:",
        "以下、文字起こしです。",
        "以下が文字起こしです。",
    ]
    for label in labels:
        if text.startswith(label):
            text = text[len(label) :].strip()
    return text


def openai_transcribe_file(
    path: Path,
    *,
    api_key: str,
    model: str,
    prompt: str,
) -> str:
    boundary = f"----codex-{uuid.uuid4().hex}"
    fields = {"model": model, "language": "ja", "response_format": "json", "prompt": prompt}
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
        for key, value in fields.items()
    ]
    parts.extend(
        [
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode(),
            path.read_bytes(),
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    data = post(
        "OpenAI",
        "https://api.openai.com/v1/audio/transcriptions",
        b"".join(parts),
        {"Authorization": f"Bearer {api_key}", "Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    text: str = data["text"]
    return text.strip()


def openai_postprocess(
    text: str,
    *,
    api_key: str,
    model: str,
    prompt: str,
) -> str:
    user_prompt = "専門語・固有語候補:\n" + prompt + "\n\n以下の書き起こしを校正してください:\n" + text
    data = post(
        "OpenAI",
        "https://api.openai.com/v1/chat/completions",
        {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": POSTPROCESS_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        },
        {"Authorization": f"Bearer {api_key}"},
    )
    corrected: str = data["choices"][0]["message"]["content"]
    return corrected.strip()


class Transcription:
    """Prepare the audio once, then time recognition and save all three formats."""

    def __init__(self, args: argparse.Namespace, backend: str) -> None:
        self.inputs = audio_inputs(args)
        self.prefix: Path = args.output_prefix
        self.model: str = args.model
        self.backend = backend
        self.started = time.perf_counter()

    def run(self, recognize: Callable[[AudioInput], Transcript], **metadata: object) -> None:
        chunks = []
        for item in self.inputs:
            print(
                f"{self.backend} {self.model}: {item['name']} {fmt_ts(item['start'])}-{fmt_ts(item['end'])}"
            )
            chunks.append({**item, "path": str(item["path"]), **recognize(item)})

        write_outputs(
            self.prefix,
            {
                "backend": self.backend,
                "model": self.model,
                "created_at": dt.datetime.now(dt.UTC).isoformat(),
                "elapsed_seconds": time.perf_counter() - self.started,
                **metadata,
                "chunks": chunks,
            },
        )


def command_prompted(args: argparse.Namespace) -> None:
    metadata = {"prompt": args.prompt}
    if args.command == "openai":
        api_key = os.getenv("OPENAI_API_KEY") or ""
        if not api_key:
            raise SystemExit("OPENAI_API_KEY is not set.")
        generate = openai_transcribe_file
        metadata["postprocess_model"] = args.text_model if args.postprocess else None
    else:
        api_key = load_gemini_api_key(args.api_key_pdf)
        generate = gemini_generate_audio_text
    previous = ""

    def recognize(item: AudioInput) -> Transcript:
        nonlocal previous
        prompt = args.prompt
        if args.use_previous_context and previous:
            prompt += "\n直前の書き起こし文脈:\n" + previous[-1200:]
        text = generate(item["path"], api_key=api_key, model=args.model, prompt=prompt)
        result = Transcript(text=text, timestamp_source="chunk")
        if args.command == "openai":
            result["raw_text"] = text
            if args.postprocess:
                print(f"Post-process {item['name']} with {args.text_model}")
                result["text"] = openai_postprocess(
                    text, api_key=api_key, model=args.text_model, prompt=args.prompt
                )
        previous = result["text"]
        return result

    Transcription(args, args.command).run(recognize, **metadata)


def command_deepgram(args: argparse.Namespace) -> None:
    api_key = load_deepgram_api_key(args.api_key_file)
    keyterms = [] if args.no_default_keyterms else list(DEFAULT_TERMS)
    keyterms.extend(args.keyterm)

    def recognize(item: AudioInput) -> Transcript:
        data = deepgram_transcribe_file(
            item["path"],
            api_key=api_key,
            model=args.model,
            language=args.language,
            smart_format=args.smart_format,
            punctuate=args.punctuate,
            keyterms=keyterms,
        )
        alternative = deepgram_extract_alternative(data)
        text = str(alternative.get("transcript") or "").strip()
        words = alternative.get("words") or []
        segments = segments_from_deepgram_words(
            words,
            chunk_start=item["start"],
            chunk_end=item["end"],
            fallback_text=text,
            joiner="" if args.language.lower().startswith("ja") else " ",
        )
        return Transcript(
            text=text, segments=segments, raw_response=data, timestamp_source="word" if words else "chunk"
        )

    Transcription(args, "deepgram").run(recognize, language=args.language, keyterms=keyterms)


def command_local(args: argparse.Namespace) -> None:
    from faster_whisper import BatchedInferencePipeline, WhisperModel  # type: ignore[import-untyped]

    job = Transcription(args, "faster-whisper")
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    options = {
        "language": "ja",
        "beam_size": args.beam_size,
        "vad_filter": True,
        "condition_on_previous_text": args.condition_on_previous_text,
        "hotwords": " ".join(DEFAULT_TERMS),
    }
    if args.batch_size > 1:
        model = BatchedInferencePipeline(model=model)
        options["batch_size"] = args.batch_size

    def recognize(item: AudioInput) -> Transcript:
        parts, info = model.transcribe(str(item["path"]), **options)
        segments = [
            Segment(start=item["start"] + part.start, end=item["start"] + part.end, text=part.text.strip())
            for part in parts
            if part.text.strip()
        ]
        return Transcript(
            text="\n".join(seg["text"] for seg in segments),
            segments=segments,
            timestamp_source="segment",
            language=info.language,
            language_probability=info.language_probability,
        )

    job.run(recognize, device=args.device, compute_type=args.compute_type)


def command_google(args: argparse.Namespace) -> None:
    try:
        from google.api_core.client_options import ClientOptions
        from google.cloud.speech_v2 import SpeechClient
        from google.cloud.speech_v2.types import cloud_speech
        from google.cloud.storage import Client as StorageClient  # type: ignore[import-untyped]
    except ImportError as exc:
        raise SystemExit(
            "Google dependencies are missing. Install: "
            "python3 -m pip install google-cloud-speech google-cloud-storage"
        ) from exc

    project = args.project or os.getenv("GOOGLE_CLOUD_PROJECT")
    bucket_name = args.bucket or os.getenv("GOOGLE_CLOUD_STORAGE_BUCKET")
    if not project or not bucket_name:
        raise SystemExit("Set GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_STORAGE_BUCKET.")

    bucket = StorageClient(project=project).bucket(bucket_name)
    options = None
    if args.location != "global":
        options = ClientOptions(api_endpoint=f"{args.location}-speech.googleapis.com")
    client = SpeechClient(client_options=options)
    config = cloud_speech.RecognitionConfig(
        auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
        language_codes=["ja-JP"],
        model=args.model,
    )
    strategy = cloud_speech.BatchRecognizeRequest.ProcessingStrategy

    def recognize(item: AudioInput) -> Transcript:
        object_name = f"{args.gcs_prefix.strip('/')}/{item['path'].name}"
        uri = f"gs://{bucket_name}/{object_name}"
        print(f"Upload {item['path']} to {uri}")
        bucket.blob(object_name).upload_from_filename(str(item["path"]))
        request = cloud_speech.BatchRecognizeRequest(
            recognizer=f"projects/{project}/locations/{args.location}/recognizers/_",
            config=config,
            files=[cloud_speech.BatchRecognizeFileMetadata(uri=uri)],
            recognition_output_config=cloud_speech.RecognitionOutputConfig(
                inline_response_config=cloud_speech.InlineOutputConfig(),
            ),
            processing_strategy=strategy.DYNAMIC_BATCHING
            if args.dynamic_batch
            else strategy.PROCESSING_STRATEGY_UNSPECIFIED,
        )
        operation = client.batch_recognize(request=request)
        response: cloud_speech.BatchRecognizeResponse = operation.result(timeout=args.timeout)  # type: ignore[no-untyped-call]
        file = response.results.get(uri)
        if file is None or file.error.code or ("inline_result" not in file and "transcript" not in file):
            raise RuntimeError(f"Google recognition failed for {item['name']}")
        transcript = file.inline_result.transcript if "inline_result" in file else file.transcript
        segments: list[Segment] = []
        cursor = item["start"]
        for result in transcript.results:
            if not result.alternatives or not (text := result.alternatives[0].transcript.strip()):
                continue
            offset = result.result_end_offset
            end = item["start"] + offset.total_seconds() if offset else cursor
            segments.append(Segment(start=cursor, end=max(end, cursor + 0.1), text=text))
            cursor = max(end, cursor)
        text = "\n".join(seg["text"] for seg in segments)
        if text and cursor == item["start"]:
            segments = [Segment(start=cursor, end=item["end"], text=text)]
        return Transcript(
            text=text,
            segments=segments,
            gcs_uri=uri,
            timestamp_source="google_result" if cursor > item["start"] else "chunk",
        )

    Transcription(args, "google-cloud-speech").run(
        recognize, location=args.location, dynamic_batch=args.dynamic_batch
    )


def segments_from_result(result: dict[str, Any]) -> list[Segment]:
    segments: list[Segment] = []
    for chunk in result.get("chunks", []):
        if chunk.get("segments"):
            segments.extend(chunk["segments"])
            continue
        text = chunk.get("text", "").strip()
        if text:
            segments.append(
                {
                    "start": float(chunk["start"]),
                    "end": float(chunk["end"]),
                    "text": text,
                }
            )
    return segments


def write_outputs(prefix: Path, result: dict[str, Any]) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    txt_path = prefix.with_suffix(".txt")
    srt_path = prefix.with_suffix(".srt")
    json_path = prefix.with_suffix(".json")
    segments = segments_from_result(result)

    with txt_path.open("w", encoding="utf-8") as txt:
        txt.write("高精度講義書き起こし\n")
        txt.write(f"backend: {result.get('backend')}\n")
        txt.write(f"model: {result.get('model')}\n")
        txt.write(f"created_at: {result.get('created_at')}\n")
        if result.get("elapsed_seconds") is not None:
            txt.write(f"elapsed_seconds: {result['elapsed_seconds']:.1f}\n")
        txt.write("\n")
        for seg in segments:
            txt.write(f"[{fmt_ts(seg['start'])} - {fmt_ts(seg['end'])}] {seg['text']}\n")

    with srt_path.open("w", encoding="utf-8") as srt:
        for idx, seg in enumerate(segments, 1):
            srt.write(f"{idx}\n{fmt_ts(seg['start'], ',')} --> {fmt_ts(seg['end'], ',')}\n{seg['text']}\n\n")

    result["segments"] = segments
    with json_path.open("w", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)

    print(f"Wrote {txt_path}")
    print(f"Wrote {srt_path}")
    print(f"Wrote {json_path}")


def command_report(args: argparse.Namespace) -> None:
    table = [
        "# Transcription Comparison Report\n",
        "| file | backend | model | elapsed_sec | suspicious_total |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    patterns = ["\n## Suspicious Patterns\n"]
    terms = ["## Term Hits\n"]
    for path in args.jsons:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not {"segments", "chunks"}.intersection(data):
            raise ValueError(f"Expected a transcript with segments or chunks: {path}")
        segments = data.get("segments") or segments_from_result(data)
        text = "\n".join(seg["text"] for seg in segments)
        suspicious = {
            "AFD_loop": len(re.findall(r"(AFDと、\s*){3,}", text)),
            "特命": text.count("特命"),
            "停止成立": text.count("停止成立"),
            "前迷惑": text.count("前迷惑"),
            "empty_or_short": int(len(text) < 100),
        }
        table.append(
            f"| {path} | {data.get('backend')} | {data.get('model')} | "
            f"{float(data.get('elapsed_seconds') or 0):.1f} | {sum(suspicious.values())} |"
        )
        patterns.append(f"### {path}\n")
        patterns.extend(f"- {key}: {count}" for key, count in suspicious.items())
        patterns.append("")
        terms.append(f"### {path}\n")
        terms.extend(f"- {term}: {text.count(term)}" for term in DEFAULT_TERMS if term in text)
        terms.append("")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(table + patterns + terms) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


def add_common_input_args(
    parser: argparse.ArgumentParser,
    command: Callable[[argparse.Namespace], None],
    chunk_seconds: float = 600.0,
) -> None:
    parser.set_defaults(func=command)
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--input-mode", choices=["samples", "full"], default="samples")
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "samples")
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--chunk-seconds", type=audio_seconds, default=chunk_seconds)
    parser.add_argument("--no-quiet-boundaries", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="High accuracy lecture transcription pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)

    samples = sub.add_parser("make-samples", help="Create three representative WAV samples.")
    samples.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    samples.add_argument("--outdir", type=Path, default=DEFAULT_OUTPUT_DIR / "samples")
    samples.add_argument("--sample-seconds", type=audio_seconds, default=300.0)
    samples.add_argument(
        "--sample-starts",
        help="Comma-separated starts in seconds or HH:MM:SS. Default: beginning, middle, ending.",
    )
    samples.set_defaults(func=write_sample_set)

    openai = sub.add_parser("openai", help="Transcribe with OpenAI gpt-4o-transcribe.")
    add_common_input_args(openai, command_prompted)
    openai.add_argument("--model", default="gpt-4o-transcribe")
    openai.add_argument("--text-model", default=os.getenv("OPENAI_TEXT_MODEL", "gpt-4.1"))
    openai.add_argument("--prompt", default=DEFAULT_PROMPT)
    openai.add_argument("--postprocess", action="store_true")
    openai.add_argument("--use-previous-context", action="store_true")

    local = sub.add_parser("local", help="Transcribe with faster-whisper, suitable for RTX/CUDA.")
    add_common_input_args(local, command_local)
    local.add_argument("--model", default="large-v3")
    local.add_argument("--device", default="cuda")
    local.add_argument("--compute-type", default="float16")
    local.add_argument("--beam-size", type=int, default=5)
    local.add_argument("--batch-size", type=int, default=1)
    local.add_argument("--condition-on-previous-text", action="store_true")

    google = sub.add_parser("google", help="Transcribe with Google Cloud Speech-to-Text chirp_3.")
    add_common_input_args(google, command_google)
    google.add_argument("--model", default="chirp_3")
    google.add_argument("--project")
    google.add_argument("--bucket")
    google.add_argument("--location", default="global")
    google.add_argument("--gcs-prefix", default="high_accuracy_transcribe")
    google.add_argument("--timeout", type=int, default=3600)
    google.add_argument("--dynamic-batch", action="store_true")

    gemini = sub.add_parser("gemini", help="Transcribe with Gemini API audio input.")
    add_common_input_args(gemini, command_prompted, chunk_seconds=300.0)
    gemini.add_argument("--model", default="gemini-2.5-flash")
    gemini.add_argument("--api-key-pdf", type=Path, default=DEFAULT_GEMINI_KEY_PDF)
    gemini.add_argument("--prompt", default=DEFAULT_PROMPT)
    gemini.add_argument("--use-previous-context", action="store_true")

    deepgram = sub.add_parser("deepgram", help="Transcribe with Deepgram Nova-3.")
    add_common_input_args(deepgram, command_deepgram, chunk_seconds=540.0)
    deepgram.add_argument("--model", default="nova-3")
    deepgram.add_argument("--language", default="ja")
    deepgram.add_argument("--api-key-file", type=Path, default=DEFAULT_DEEPGRAM_KEY_FILE)
    deepgram.add_argument("--smart-format", action=argparse.BooleanOptionalAction, default=True)
    deepgram.add_argument("--punctuate", action=argparse.BooleanOptionalAction, default=True)
    deepgram.add_argument("--keyterm", action="append", default=[])
    deepgram.add_argument("--no-default-keyterms", action="store_true")

    report = sub.add_parser("report", help="Create a comparison report from output JSON files.")
    report.add_argument("--jsons", type=Path, nargs="+", required=True)
    report.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "comparison_report.md")
    report.set_defaults(func=command_report)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
