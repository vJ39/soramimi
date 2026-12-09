# soramimi: 手元の音声を「空耳っぽいカタカナ」にする道具(Rust 版)

`python/`(Python 版)と同じ働き・同じ引数を、Rust の 1 本の実行ファイルにしたもの。
空耳クイズの例題づくり用。手元の音声ファイルを、日本語として聞き取らせて、カタカナにする。
全部その PC の中で動く。**音声を外へ送らない・URL を受け取らない・曲名を調べない**。ネットに出るのは、認識モデルの初回の取得だけ。

独立した cargo プロジェクト。

## 入れ方

1. Rust(`rustup`)を入れる。
2. ffmpeg(`ffprobe` を含む)を入れる。`.webm`(Opus)などを読むために子プロセスで呼ぶ。
   - Mac: `brew install ffmpeg`
3. ビルドする。

```
git clone https://github.com/vJ39/soramimi
cd soramimi
cargo build --release              # CPU
cargo build --release --features metal   # Mac の GPU(Metal)
```

できあがり: `target/release/soramimi-rs`。ffmpeg が無いときは、入れ方を言って終わる。

初回の実行だけ、認識モデル(`tiny` は約 150MB)を Hugging Face Hub から取得する。置き場は Hugging Face の標準のキャッシュ(`~/.cache/huggingface/`、`HF_HOME` で変えられる)。Git には入らない。

## 使い方

```
soramimi-rs 自分の音声.mp3
soramimi-rs 自分の音声.wav --start 0:12 --end 0:20 --candidates 3
soramimi-rs 自分の音声.webm --json
```

- `--start` `--end`: 時刻。`22:00`(分:秒)・`1:02:03`(時:分:秒)・`1320`(秒)のどれでも書ける。その区間だけ。長い区間は 30 秒ずつに切って認識する(Whisper の窓)。
- `--model`: `tiny`(既定)`base` `small`。大きいほど正確になるが、**空耳らしさは減る**(間違えてくれないため)。
- `--candidates N`: 温度を変えて N 案(温度 0、0.3、0.6…)。案が多いほど崩れる。同じ読みの繰り返しは縮める。乱数の種は固定なので、同じ入力なら同じ案が出る。
- `--json`: 区間・案・文字数を JSON で出す。形は Python 版と同じ(`start` `end` `candidates[{text, chars}]`)。

出力の例: `00:12.3-00:15.8  カタカナノ ソラミミ  (9字)`。かっこの数は空白を除いた文字数。
X の投票の 25 文字の上限とは別(空耳の文字は問題文に入る)。

## 限界(正直に)

- 歌と伴奏が重なると、精度が大きく落ちる。声だけが聞こえる区間(イントロ・ブレイク)を `--start` `--end` で切ると良い。
- 認識器は日本語に固定している。無音・楽器だけの区間は、それらしい文を作り出す(でたらめが出る。例: 無音から「ご視聴ありがとうございました」)。
- 出るのは「案」。使える空耳かは、人が聞いて選ぶ。
- **漢字のカタカナ読みは付けていない**(Python 版は `pykakasi` があれば付ける)。認識結果にある漢字は、そのまま出る(字数にも数える)。かなだけの結果を使うか、人が読みを直す。
- ボーカルを分ける処理(Demucs など)は付けていない。
- タイムスタンプは Whisper 自身が出すもので、数秒ずれることがある。
- Linux でのビルドと、偽の認識器でのテスト、合成音(正弦波・無音)での通し試験までを確かめている。Mac(Metal)と実際の音声での確認は、手元で行う。

## 決まり

- 音声は、自分で用意した、使ってよいものだけ。実際の歌詞は載せない(空耳の文だけ)。
- 音声ファイル・モデルは Git に入れない(`.gitignore` 済み)。
- `assets/melfilters80.bytes` は candle の whisper の例(MIT / Apache-2.0)にある、mel フィルタの数表。

## 使っている crate

`candle-core` / `candle-nn` / `candle-transformers` 0.11.1(Whisper)、`tokenizers` 0.23、`hf-hub` 0.4.3(モデル取得。1.0 系は rustc 1.95 以上が要るため 0.4 系)、`clap` 4、`serde` / `serde_json`、`rand` 0.10、`byteorder`、`anyhow`。

## テスト

```
git clone https://github.com/vJ39/soramimi
cd soramimi
cargo test
```

認識器(`Recognizer`)と音の取り出し(`AudioSource`)は差し替えられる形なので、偽物で試す。音声もモデルも ffmpeg も要らない。
