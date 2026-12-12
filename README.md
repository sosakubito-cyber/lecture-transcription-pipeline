# 講義音声の文字起こしを5方式で比較する

講義の冒頭・中盤・終盤を各5分ずつ切り出し、同じ音声で専門語の誤りや字幕の時刻を確認できます。全文を処理する前に、[方式別の手順](README_high_accuracy_transcription.md)で使う方式を選んでください。

## Python 3.11 で代表区間を作る

`audio/lecture.wav` は手元の音声ファイルに置き換えてください。この手順は音声を外部に送信しません。

```bash
python3 -m pip install -r requirements_high_accuracy.txt
python3 high_accuracy_transcribe.py make-samples --audio audio/lecture.wav
```

## 合成音声で出力を検証する

5方式の応答をテスト用に固定し、実際にWAVを切り出して本文・字幕・JSONを検査します。APIキーやGPUは不要です。実音声の認識精度と利用料金は測定しません。

```bash
python3 -m unittest discover -v
```

## 音声の送信先と字幕時刻

| コマンド | 処理先 | 字幕の時刻 |
| --- | --- | --- |
| `local` | 手元の faster-whisper | 発話区間 |
| `deepgram` | Deepgram Nova-3 | 単語の開始・終了 |
| `google` | Cloud Storage と Google Speech-to-Text V2 | 認識結果の終了時刻 |
| `openai` | OpenAI | 分割した音声の開始・終了 |
| `gemini` | Gemini API | 分割した音声の開始・終了 |

単語や認識結果の時刻がない場合は、音声区間の時刻を使います。`google` でアップロードしたWAVはバケットに残ります。

## 保存先と取り扱い

生成物は `high_accuracy_runs/` に置き、音声・書き起こし・認証情報は共有しないでください。書き起こしの本文はJSONにも含まれます。

[方式別の実行例](README_high_accuracy_transcription.md) · [成果物一覧](PROJECT_INDEX.md) · [プロジェクトメモ](PROJECT.md) · [Gitの除外設定](.gitignore)
