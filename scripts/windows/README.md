# Windows で使う

Mac は [scripts/mac](../mac/README.md) を見てください。

## 準備

64bit の Python 3.9〜3.12 が必要です（tinysoundfont の Windows 用ビルドが 3.12 までのため）。
3.13 以降が入っていても、3.12 などを並べて入れれば `setup.ps1` がそちらを選びます。
リポジトリのフォルダで、PowerShell から：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\setup.ps1
.venv\Scripts\Activate.ps1
```

`setup.ps1` が `.venv` を作り、numpy・scipy・soundfile・tinysoundfont、`tools/` 用の pedalboard・mido、komorebi 本体を入れ、
音源 GeneralUser GS（約32MB）を `%USERPROFILE%\.komorebi\soundfonts` に取得します。

有効化したあとは、[README](../../README.md) の `python -m komorebi ...` がそのまま使えます。

## Windows だけの違い

- iOS 用の CAF は soundfile、AAC は ffmpeg で書き出します。`chiptune` を使うときは、ffmpeg を PATH に入れてください。
- 長い Ogg を `soundfile.write()` で一度に書くと、スタックオーバーフローで Python ごと落ちます。
  Ogg を書くコードを足すときは `komorebi/formats.py` の `write_ogg()` を使ってください。
- Surge XT を使う曲（`tools/anthem_hikari.py`、`tools/futurebass_hikari.py`）は、Windows では未確認です。
