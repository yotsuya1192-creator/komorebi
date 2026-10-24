# komorebi（木漏れ日）

短い朝のBGMを、シードから毎回作曲して、録音された楽器の音で鳴らす小さな作曲エンジンです。
SNSのリール動画、アプリのアラーム音、作業用BGMなどに使うために作りました。曲はすべてこのエンジンが書くオリジナルです。

## できること

- **20のスタイル**：sunrise（lo-fi）、citypop、dream、rainy、nostalgic、jazzhop、bossa、cyber、kalimba、cinematic、
  lofipiano、folk、futurefunk、ambient、waltz と、素朴で温かい nukumori・ocarina・lullaby・hearth・toybox
- **作曲**：コード進行に沿って、なめらかにつながる和音、パッドや弦、アルペジオ、4小節の主旋律（問い→答え→問い→着地）、ベース、ドラムを書きます
- **濁らない和音**：開いた配置、低音域で2度を作らない、maj7 はルートを抜くか6度の和音に置き換える、コードが変わる瞬間に前の音を切る
- **録音された楽器で演奏**：General MIDI の SoundFont（既定は GeneralUser GS）でピアノ、エレピ、ギター、ベース、弦、管、ドラムキットを鳴らします
- **ミックス**：ステレオ配置、ホール/ルームの残響、キックのサイドチェイン、テープの揺れ、コンプ、リミッター
- **背景音（任意）**：鳥、雨粒、波、風、風鈴、電車、街、台所。どれも「粒のある音」だけで、ジーッという連続ノイズは使いません
- **アラーム音**：温かい系の曲を、継ぎ目のないループ（Android 用 Ogg、iOS 用 CAF）で書き出します

## 準備

```sh
git clone https://github.com/yotsuya1192-creator/komorebi.git
cd komorebi
python3 -m venv .venv && . .venv/bin/activate   # 任意（今の Python 環境に入れてもよい）
scripts/setup.sh
```

`setup.sh` が numpy・scipy・soundfile、tinysoundfont（C 拡張だけ使うので依存なしで入れます）、komorebi 本体を入れ、
音源 GeneralUser GS（約32MB）を作者の公式リポジトリから `~/.komorebi/soundfonts` に取得します。
音源がない状態で作曲すると、初回に自動で取得します。別の SoundFont を使うときは `KOMOREBI_SOUNDFONT=/path/to/font.sf2`。
Python 3.9 以上で動きます。

## 使い方

```sh
python -m komorebi list                                  # スタイルと背景音の一覧
python -m komorebi render nukumori -a birds -s 20 --seed 3 -o morning.wav
python -m komorebi songs -s 30 -o songs                  # 全スタイルを1曲ずつ（Ogg）
python -m komorebi demo -o demo                          # 全スタイル15秒、合う背景音つき（WAV）
python -m komorebi alarm -o alarm-tones --prefix myapp   # アラーム音のループ
```

```python
import numpy as np, komorebi
rng = np.random.default_rng(42)
music = komorebi.song(15, "nukumori", rng)          # (n, 2)、平均 -18 dBFS ほど
ambience = komorebi.AMBIENCES["birds"](15, rng)     # モノラル、控えめ
komorebi.render("out.wav", music, ambience)         # フェード、-1 dBFS に制限、16bit WAV で保存
```

同じシードからは同じ曲ができます。

## songs/

`python -m komorebi songs -s 30` で書き出した各スタイル1曲ずつ（30秒、Ogg Vorbis）です。

## 音源のライセンス

GeneralUser GS（S. Christian Collins）のライセンスでは、個人・商用を問わず自分の音楽制作に制限なく使え、収録サンプルも
収益を得る作品に使えます（クレジット表記は不要）。SoundFont 本体はこのリポジトリに含めず、`scripts/fetch_soundfont.sh`
で作者の公式リポジトリから取得します。詳しくは取得した `GeneralUser-GS-LICENSE.txt` を読んでください。

## このリポジトリのライセンス

All rights reserved. コードと書き出した曲の権利は作者にあります。
