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
git clone --depth 1 https://github.com/yotsuya1192-creator/komorebi.git   # --depth 1: 古い履歴を省いて軽く取り込む
cd komorebi
```

続きは OS ごとに分けてあります。

| OS | 手順と注意点 | セットアップ |
| --- | --- | --- |
| Mac（Linux も同じ） | [scripts/mac](scripts/mac/README.md) | `scripts/mac/setup.sh` |
| Windows | [scripts/windows](scripts/windows/README.md) | `scripts\windows\setup.ps1` |

曲を作るコード（`komorebi/` と `tools/`）は共通です。OS による違いは `komorebi/formats.py` が自動で切り替えるので、
OS ごとにコードやブランチを分ける必要はありません。

GeneralUser GS の紹介・最新版・ライセンスは、作者 S. Christian Collins さんのサイト
[GeneralUser GS](https://www.schristiancollins.com/generaluser.php) を見てください。
音源がない状態で作曲すると、初回に自動で取得します。別の SoundFont を使うときは、環境変数 `KOMOREBI_SOUNDFONT` に .sf2 のパスを入れます。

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

### 曲の構成

コマンドで書き出す曲は、イントロ → A → B → A → 終わり の構成です。A と B は別のコード進行と別のメロディで、楽器は場面ごとに
出入りし、指定した長さの中で最後の和音まで鳴り終わります。音量はピークではなく -16 LUFS に揃えます。
スタイルごとの設定は `komorebi/styles.py`、組み立ては `komorebi/arrange.py` にあります。Python からは `komorebi.arrange` を使います。

```python
from komorebi import arrange
arrange.render("out.wav", arrange.song(30, "nukumori", np.random.default_rng(115)))
```

終わりまで書くので、短すぎる長さ（スタイルにより 5.5〜11 秒が下限）では作れません。`--classic` を付けると、1つのコード進行を好きな長さだけ
繰り返す最初の作曲方法になります。`komorebi.song()` とアラーム音は、こちらの方法のままです。

## songs/

`python -m komorebi songs -s 30` で書き出した各スタイル1曲ずつ（30秒、Ogg Vorbis）です。
聴く：[nukumori](songs/15-nukumori.ogg)・[citypop](songs/02-citypop.ogg)・[cinematic](songs/10-cinematic.ogg)・[jazzhop](songs/06-jazzhop.ogg)・[waltz](songs/20-waltz.ogg)

## 曲のダウンロード（Releases）

新しく作った曲は、リポジトリを重くしないように [Releases](https://github.com/yotsuya1192-creator/komorebi/releases) に置いています。聴きたい曲だけをダウンロードできます。

| 曲 | 内容 |
| --- | --- |
| [光の方へ v5](https://github.com/yotsuya1192-creator/komorebi/releases/download/songs-2026-12/hikari-no-hou-e-v5.m4a) | 128 BPM、3分11秒。低音とメリハリを強めた EDM 版。ほかの曲より平均音量が約 6 dB 大きい（-10 LUFS） |
| [迅雷](https://github.com/yotsuya1192-creator/komorebi/releases/download/songs-2026-12/jinrai.m4a) | 174 BPM、2分50秒。重低音のドラムンベース |
| [雨上がりのスウィング](https://github.com/yotsuya1192-creator/komorebi/releases/download/songs-2026-12/ameagari-no-swing.m4a) | 138 BPM、3分10秒。5人編成のジャズ |

「光の方へ v5」と「雨上がりのスウィング」はピアノの音源にクレジットが必要です（[音源のライセンス](#音源のライセンス)）。

### 曲はリポジトリに入れない

書き出した曲や音源は Releases に置き、リポジトリには曲を作るプログラム（楽譜）だけを入れます。一度入れた曲は、あとで消しても
履歴に残って、取り込む人全員の容量になるためです。`scripts/check_no_song_data.py` が、次のものを自動で止めます。

- 音・音源・動画・圧縮ファイル（`.ogg` `.m4a` `.wav` `.sf2` `.zip` など。名前を変えても中身で分かります）
- 200 KB を超えるファイル

コミットするとき（`git config core.hooksPath .githooks`。セットアップで自動的に入ります）と、GitHub の PR で調べます。
前から `songs/` にある曲は、そのまま残しています。

## 8bit（チップチューン）

`komorebi/chiptune.py` はファミコンの音源を手本にした小さな音源チップと、MML（Music Macro Language）の
シーケンサーです。録音された楽器ではなく、矩形波・三角波・ノイズをその場で合成します。

- **矩形波 2ch**（デューティ 12.5/25/50/75%、音量16段階、PolyBLEP で高音の折り返しを抑える）
- **三角波 1ch**（32段の階段状の波形、音量なし）、**ノイズ 1ch**（15bit LFSR、16段の周期、短周期モード）
- 任意で **VRC6 風の拡張音源**（矩形波2ch＋ノコギリ波）
- 実機と同じ非線形ミキサーと出力フィルタ、音程は実機のタイマー周期に丸め、エンベロープ・アルペジオ・
  ビブラートは 60Hz のフレーム単位で動きます
- ドラム行の `K`（キック）は三角波を2フレームだけ借りて、実機のドライバーのような「ドスッ」を作ります

```text
t150 l8 o4 v12 @2  c d e f g4 g4 | a a a a g2          ← 1チャンネル分の MML
@e lead;  @a 0,4,7;  @v 12,18;  @s -24,8;  [ ... ]3   ← エンベロープ・アルペジオ・ビブラート・スライド・繰り返し
K8 H8 S8 H8                                           ← ドラム行（K S H O X T R）
```

`komorebi/chip_songs.py` に WakeSquat Adventure 用のオリジナル曲（フィールド、バトル、エリアボス、勝利ファンファーレ、
宝箱）と効果音17種が入っています。メロディは手書き、ベース・分散和音・ドラムはコード譜から自動で書き起こすので、
和声とメロディがずれません。

```sh
python -m komorebi chiptune -o chiptune --prefix adv   # android/ (Ogg), ios/ (AAC m4a と CAF), master/ (WAV)
```

ループ曲は2周分を鳴らして2周目だけを切り出すので、最後の小節のエコーが頭にも乗った、継ぎ目のないループになります。

`komorebi/chip_area_songs.py` はエリア2〜12の戦闘曲とエリアボス曲（計22曲）です。キー・旋法・テンポ・8小節×2の
コード譜・リズム・音色だけを手で決め、メロディはそこから組み立てます（強拍は必ず和音の音、弱拍は音階の順次進行、
2小節の動機→反復→応答→終止）。同じ設計からは毎回同じ曲になります。数が多いので 22.05kHz・強めの圧縮で書き出し、
1曲あたり約130KB（Ogg）／120KB（AAC）です。

## ゲーム音楽：ホラーと感動系（録音されたオーケストラ）

GM の SoundFont ではなく、1音ずつ録音されたオーケストラとグランドピアノで鳴らす曲です。

```sh
python -m komorebi fetch                         # 音源を取得（約1.5GB、最初の1回だけ。~/.komorebi/samples）
python -m komorebi scores -o scores              # 全部を書き出す（Ogg。--wav で 24bit WAV）
python -m komorebi scores chase jumpscare        # 一部だけ
```

| 名前 | 曲 | 使いどころ |
| --- | --- | --- |
| `until-we-meet` | また会う日まで（2分49秒） | 別れ・エンディング。ピアノ → ソロバイオリン → 全員 → ピアノ |
| `room-with-a-light` | 灯りの残る部屋（53秒ループ） | 回想・拠点。ステム `piano` `strings` `tune` |
| `empty-corridor` | 誰もいない廊下（73秒ループ） | 探索。ステム `base` `unease` `danger` |
| `chase` | 追ってくる（38秒ループ、152 BPM） | 追跡・戦闘。ステム `base` `tension` `danger` |

スティンガー（一発もの）：`jumpscare` `reveal` `behind-you` `door` `game-over` `safe-room` `memory` `reunion`

- **ループ**：終わりの余韻を頭に折り返すので、継ぎ目がありません
- **ステム**：同じ長さで、全部足すと完成版と同じ音になります。ゲームでは全ステムを同時に再生しておき、敵が近づいたら
  `unease`、見つかったら `danger` の音量を上げる、という使い方ができます
- 書き出した曲は `songs/game/`。クレジットの文面は一緒に出る `CREDITS.txt` にあります

曲を作るための部品：

- `komorebi/samples.py`：弦（通常・トレモロ・スピッカート・ピチカート）、ソロバイオリン、ハープ、木管、金管、ティンパニ、
  グロッケン、ピアノの28種と、ゴングや金属音など21種。弱い録音と強い録音を強弱カーブで混ぜるので、伸ばした音がふくらみます。
  `legato=True` で音がつながり、`punch=True` で即座に強く鳴り、`bend` で音程が滑ります
- `komorebi/dread.py`：ホラー用の合成音。うなるドローン、ウォーターフォン風の金属音、ささやき、心音、サブドロップ、
  終わらない上昇音、壊れかけの再生機 `haunt()`
- `komorebi/space.py`：コンサートホールの残響、LUFS での音量合わせ、トゥルーピークのリミッター
- `komorebi/scores.py`：上の曲。拍で音符を書くと、席の位置と残響まで付けて鳴らす `Stage` があります

```python
from komorebi import scores
s = scores.Stage(8, [(0, 60)], loop=True)                       # 8拍、60 BPM
s.play("mix", "cellos", [(0, 4, 50, 1), (4, 4, 48, 1)], dyn=[(0, .2), (4, .8), (8, .2)], legato=True)
mix, stems = s.finish(target=-18)
```

## 音源のライセンス

**クレジットが必要な音源**：ピアノの Salamander Grand Piano v3（Alexander Holm）は CC BY 3.0 です。ピアノを使った曲
（`until-we-meet` `room-with-a-light` `empty-corridor` `game-over` `safe-room`、「光の方へ v5」「雨上がりのスウィング」）を公開するときは、ゲームのクレジットなどに
「Piano: Salamander Grand Piano by Alexander Holm (CC BY 3.0)」と書いてください。
オーケストラの VSCO 2 Community Edition（Versilian Studios / Sam Gossner）は CC0 で、表記は義務ではありません（作者は希望しています）。

GeneralUser GS（S. Christian Collins）のライセンスでは、個人・商用を問わず自分の音楽制作に制限なく使え、収録サンプルも
収益を得る作品に使えます（クレジット表記は不要）。SoundFont 本体はこのリポジトリに含めず、セットアップのときに
取得します。GeneralUser GS について、また最新版の入手先とライセンスの全文は、作者のサイトの
[GeneralUser GS のページ](https://www.schristiancollins.com/generaluser.php) を見てください。
取得したライセンスは `~/.komorebi/soundfonts/GeneralUser-GS-LICENSE.txt` にも保存されます。

## このリポジトリのライセンス

All rights reserved. コードと書き出した曲の権利は作者にあります。

## EDM（Surge XT と自作シンセ）

- `komorebi/synth.py`：numpy だけで鳴らす EDM 向けの音源。スーパーソウ（しゃくり上げ、揺れ、ゆっくりした音程の揺らぎ、開いていくフィルター）、
  プラック、サブ、808、キック、フォルマントで歌う `sing()`（音をつないで歌い、母音が変わり、ビブラートが育つ）、簡易 OTT。
  どの音にも立ち上がりと余韻を付けること（一瞬で鳴って一瞬で切れる音は安っぽく聞こえる）。
- `komorebi/surge.py`：Surge XT（GPL3、作った音は自分のもの）の .fxp 音色を pedalboard から鳴らします。
  Surge は `~/.wakeframe-tools/surge-xt`（`KOMOREBI_SURGE` で変更可）に、プラグインと SurgeXTData を並べて置きます。
  `pip install pedalboard mido` が必要です。
- `tools/futurebass_hikari.py`：「光の方へ」フューチャーベース版（150 BPM）。`tools/anthem_hikari.py` は 128 BPM のダンスポップ版。
  書き出した音は `songs/anthem/`。音量はほかの曲と同じ -16 LUFS です。
- `tools/anthem_hikari_v5.py`：「光の方へ」v5（128 BPM、約3分11秒）。v3 の旋律のまま、録音されたピアノと弦、変化をつけた2番、
  ピアノとバイオリンのブリッジ、下のハモリを加えた EDM 版です。サビの直前は無音にし、サブ・キック・歪んだベースで低音を
  大きくしています。Surge XT は不要で、`python -m komorebi fetch` の音源を使います（**ピアノはクレジットが必要**）。
  [Releases](#曲のダウンロードreleases) の曲は、このあと `tools/louder.py` で -10 LUFS まで上げたものです。

```sh
python tools/futurebass_hikari.py out.wav
```

## ドラムンベース

`tools/dnb_jinrai.py`：「迅雷」（F マイナー、174 BPM、約2分50秒）。重低音を主役にした、速くて重いドラムンベースです。

- **構成**：弦の刻みと雷のような太鼓のイントロ → ビルド → ドロップ1 → 弦が歌う静かなブリッジ → ビルド → 半分の速さのドロップ → 全速のドロップ2 → アウトロ
- **ベース**：きれいなサイン波のサブと、歪ませたノコギリ波を動くフィルターに通した「うなり」の2段重ね。1音ごとにフィルターの動き（閉じる・開く・揺れる）を書きます
- **メリハリ**：ドロップの直前は残響ごと無音にし、静かな場面とは約8 LU の差を付けます
- **ドンシャリ**：低音と高音を上げ、中域をへこませた音作りです
- **音源**：弦・ホルン・太鼓は CC0 の VSCO 2、ドラムの一部は GeneralUser GS。クレジットは不要です

書き出した曲は [Releases](#曲のダウンロードreleases) にあります。先に `python -m komorebi fetch` で音源を取得しておきます。平均の音量はほかの曲と同じ -16 LUFS です。

```sh
python tools/dnb_jinrai.py out.wav
```

## ヘビメタ（モトクロス／ラリー）

`tools/metal_rally.py`：「ダートを駆けろ」（E マイナー、168 BPM、約1分26秒）。モトクロスやラリーの映像に合う、疾走感のあるヘビメタです。

- **イントロ**：numpy で合成した2ストロークのバイクがアイドリングし、空ぶかしを2回してから、ギアを上げながら左から右へ走り抜けます
- **構成**：刻みのギャロップリフ → Aメロ → プリコーラス（スネアが8分から16分へ） → サビ（ツーバス） → リフ → ギターソロ → サビ → アウトロ
- **ギター**：GeneralUser GS の Distortion Guitar（左）と Overdriven Guitar（右）を2本録りして左右に振り、それぞれ歪みとキャビネットの段を通します。ブリッジミュートは短い音に低域フィルターをかけて作ります
- **ベースとドラム**：歪ませたピック弾きのベース。ドラムは GM の Power Kit に、ツーバスが埋もれないよう短い合成キックを重ねます

書き出した音は `songs/rally/`。音量はほかの曲と同じ -16 LUFS です。

```sh
python tools/metal_rally.py out.wav
```

## ジャズ

`tools/jazz_ameagari.py`：「雨上がりのスウィング」（F メジャー、138 BPM、約3分10秒）。小さなクラブで演奏する5人編成のミディアムスウィングです。

- **構成**：イントロ → テーマ（AABA 32小節） → ピアノソロ（AA） → ビブラフォンソロ（BA） → ギターソロ → 合奏4小節とドラムソロ4小節 → 後テーマ（BA） → ゆっくり終わるエンディング
- **テーマの響き**：ピアノは旋律の下に4声の和音を付けて弾く「ロックハンド」、ビブラフォンが上の旋律、ギターが1オクターブ下を重ねます
- **手書きと自動**：メロディとソロは手書き。ウォーキングベースはコード譜の上で一番なめらかな道筋を探し、ピアノの伴奏は動きの少ない和音を選んで、旋律と半音でぶつかる音を抜きます
- **音源**：ピアノは録音されたグランドピアノ（Salamander、**公開するときはクレジットが必要**）、ほかは GeneralUser GS と、ベースの指弾きのアタックに VSCO 2。ブラシで円を描く音は合成です

書き出した曲は [Releases](#曲のダウンロードreleases) にあります。音量はほかの曲と同じ -16 LUFS です。先に `python -m komorebi fetch` で音源を取得しておきます。

```sh
python tools/jazz_ameagari.py out.wav
```

## 音量を上げる

`tools/louder.py` は、できあがった曲（WAV）の平均音量を上げます。鋭いピークをなめらかに丸め、残りをリミッターで抑えながら、
指定した音量（省略すると -10 LUFS）になるまで持ち上げます。上げるほど、静かな場面とサビの差は縮みます。

```sh
python tools/louder.py out.wav loud.wav -10
```
