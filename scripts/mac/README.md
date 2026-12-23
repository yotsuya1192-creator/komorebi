# Mac で使う

Linux でも同じ手順です。Windows は [scripts/windows](../windows/README.md) を見てください。

## 準備

Python 3.9 以上が必要です。リポジトリのフォルダで：

```sh
python3 -m venv .venv && . .venv/bin/activate   # 任意（今の Python 環境に入れてもよい）
scripts/mac/setup.sh
```

`setup.sh` が numpy・scipy・soundfile、tinysoundfont（C 拡張だけ使うので依存なしで入れます）、komorebi 本体を入れ、
音源 GeneralUser GS（約32MB）を `~/.komorebi/soundfonts` に取得します。音源だけを取り直すときは `scripts/mac/fetch_soundfont.sh`。

`tools/` の曲を書き出すときは、`pip install pedalboard mido` も必要です。

## Mac だけの違い

- iOS 用の CAF と AAC は、標準で入っている `afconvert` で書き出します（ffmpeg は不要）。
- Linux には `afconvert` がないので、CAF は soundfile、AAC は ffmpeg で書き出します。
