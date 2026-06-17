# nanochat

![nanochat logo](dev/nanochat.png)
![scaling laws](dev/scaling_laws_jan26.png)

nanochat は、LLM を学習するための最もシンプルな実験ハーネスです。単一の GPU ノードで動作するように設計されており、コードはミニマルでハッキングしやすく、トークナイザ・事前学習・ファインチューニング・評価・推論・チャット UI まで、LLM の主要なステージをすべてカバーしています。たとえば、2019 年には学習に約 $43,000 かかった GPT-2 相当の能力を持つ LLM を、わずか $48（8XH100 GPU ノードで約 2 時間）で自分用に学習し、おなじみの ChatGPT ライクな Web UI で会話することができます。スポットインスタンスを使えば、総コストは約 $15 に近づきます。さらに一般的には、nanochat は単一の複雑さのダイヤル `--depth`（GPT トランスフォーマーモデルの層数。GPT-2 相当はおおよそ depth 26 にあたります）を設定するだけで、compute-optimal（計算最適）なモデルのミニシリーズ全体を学習できるよう、最初から設定されています。その他のすべてのハイパーパラメータ（トランスフォーマーの幅、ヘッド数、学習率の調整、学習ホライズン、重み減衰など）は、最適な形で自動的に計算されます。

このリポジトリに関する質問は、Devin/Cognition の [DeepWiki](https://deepwiki.com/karpathy/nanochat) でリポジトリについて質問するか、[Discussions タブ](https://github.com/karpathy/nanochat/discussions) を使うか、Discord の [#nanochat](https://discord.com/channels/1020383067459821711/1427295580895314031) チャンネルに立ち寄っていただくことをおすすめします。

## GPT-2 到達時間（Time-to-GPT-2）リーダーボード

現在、開発の主な焦点は、最も多くの計算量を必要とする事前学習ステージのチューニングにあります。modded-nanogpt リポジトリに触発され、また進捗とコミュニティの協力を促すために、nanochat は「GPT-2 スピードラン」のリーダーボードを維持しています。これは、DCLM CORE スコアで測定される GPT-2 相当の能力に nanochat モデルを学習させるのに必要な実時間（wall-clock time）です。[runs/speedrun.sh](runs/speedrun.sh) スクリプトは、GPT-2 相当のモデルを学習して会話するための基準となる方法を常に反映しています。現在のリーダーボードは以下の通りです。

| 順位 | 時間 | 検証BPB | COREスコア | 説明 | 日付 | コミット | 貢献者 |
|---|-------------|---------|------|-------------|------|--------|--------------|
| 0 | 168 hours | - | 0.2565 | Original OpenAI GPT-2 checkpoint | 2019 | - | OpenAI |
| 1 | 3.04 | 0.74833 | 0.2585 | d24 baseline, slightly overtrained | Jan 29 2026 | 348fbb3 | @karpathy |
| 2 | 2.91 | 0.74504 | 0.2578 | d26 slightly undertrained **+fp8** | Feb 2 2026 | a67eba3 | @karpathy |
| 3 | 2.76 | 0.74645 | 0.2602 | bump total batch size to 1M tokens | Feb 5 2026 | 2c062aa | @karpathy |
| 4 | 2.02 | 0.71854 | 0.2571 | change dataset to NVIDIA ClimbMix | Mar 4 2026 | 324e69c | @ddudek @karpathy |
| 5 | 1.80 | 0.71808 | 0.2690 | autoresearch [round 1](https://x.com/karpathy/status/2031135152349524125) | Mar 9 2026 | 6ed7d1d | @karpathy |
| 6 | 1.65 | 0.71800 | 0.2626 | autoresearch round 2 | Mar 14 2026 | a825e63 | @karpathy |

私たちが最も重視する指標は「GPT-2 到達時間」、つまり 8XH100 GPU ノードで GPT-2（1.6B）の CORE 指標を上回るのに必要な実時間です。GPT-2 の CORE スコアは 0.256525 です。2019 年には GPT-2 の学習に約 $43,000 かかっていたので、7 年間にわたるスタック全体の多くの進歩のおかげで、今ではこれをはるかに高速に、しかも $100 を大きく下回るコストで実現できるのは驚くべきことです（たとえば現在の約 $3/GPU/時 では、8XH100 ノードは約 $24/時 なので、2 時間で約 $48 です）。

リーダーボードの解釈方法や貢献方法に関する詳しいドキュメントは [dev/LEADERBOARD.md](dev/LEADERBOARD.md) を参照してください。

## はじめ方

### セットアップ

nanochat は依存関係の管理に [uv](https://docs.astral.sh/uv/) を使用します。インストールするには:

```bash
uv sync --extra gpu    # Use for CUDA (A100/H100/etc.)
uv sync --extra cpu    # (or) Use for CPU-only / MPS
source .venv/bin/activate
```

開発用（pytest, matplotlib, ipykernel, transformers などを追加）:

```bash
uv sync --extra gpu --group dev
```

### GPT-2 を再現して会話する

最も楽しめるのは、自分だけの GPT-2 を学習して会話することです。そのためのパイプライン全体は、8XH100 GPU ノードで実行されるように設計された単一のファイル [runs/speedrun.sh](runs/speedrun.sh) に含まれています。お好みのプロバイダ（たとえば私は [Lambda](https://lambda.ai/service/gpu-cloud) を使っていて気に入っています）から新しい 8XH100 GPU ボックスを起動し、学習スクリプトを実行しましょう:

```bash
bash runs/speedrun.sh
```

実行には約 3 時間かかるので、screen セッション内で実行するとよいでしょう。完了したら、ChatGPT ライクな Web UI で会話できます。ローカルの uv 仮想環境がアクティブであること（`source .venv/bin/activate` を実行）を再度確認してから、サーブします:

```bash
python -m scripts.chat_web
```

そして表示された URL にアクセスします。正しくアクセスするように注意してください。たとえば Lambda では、現在いるノードのパブリック IP の後にポートを付けます。例: [http://209.20.xxx.xxx:8000/](http://209.20.xxx.xxx:8000/) など。あとは普段 ChatGPT と話すように、自分の LLM と話してみましょう! 物語や詩を書かせてみてください。あなたが誰なのかを尋ねてハルシネーションを見てみましょう。空はなぜ青いのか、あるいはなぜ緑なのかを尋ねてみましょう。スピードランは 4e19 FLOPs の能力モデルなので、まるで幼稚園児と話しているような感覚です :)。

---

<img width="2672" height="1520" alt="image" src="https://github.com/user-attachments/assets/ed39ddf8-2370-437a-bedc-0f39781e76b5" />

---

いくつか補足です:

- このコードは Ampere の 8XA100 GPU ノードでも問題なく動作しますが、少し遅くなります。
- すべてのコードは `torchrun` を省略すれば単一の GPU でも問題なく動作し、ほぼ同一の結果を生成します（コードは自動的に勾配累積に切り替わります）が、8 倍の時間を待つ必要があります。
- GPU の VRAM が 80GB 未満の場合、一部のハイパーパラメータを調整しないと OOM（メモリ不足）になります。スクリプト内の `--device-batch-size` を探して、収まるまで減らしてください。たとえば 32（デフォルト）から 16、8、4、2、あるいは 1 まで下げます。それ以下にする場合は、もう少し中身を理解して工夫する必要があります。
- コードの大部分はかなり素朴な PyTorch なので、それをサポートするもの（xpu, mps など）であれば何でも動作するはずですが、私自身がこれらのコードパスをすべて検証したわけではないので、とがった部分があるかもしれません。

## 研究者向け情報

研究者で nanochat の改善に協力したい場合、注目すべき 2 つのスクリプトは [runs/scaling_laws.sh](runs/scaling_laws.sh) と [runs/miniseries.sh](runs/miniseries.sh) です。関連ドキュメントは [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) を参照してください。すばやい実験（約 5 分の事前学習）には、12 層のモデル（GPT-1 サイズ）を学習するのがお気に入りのスケールです。たとえば次のようにします:

```
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth=12 \
    --run="d12" \
    --model-tag="d12" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \
```

これは wandb（run 名 "d12"）を使用し、CORE 指標を最後のステップでのみ実行し、中間チェックポイントのサンプリングと保存を行いません。私はコードの何かを変更し、d12（または d16 など）を再実行して、改善したかどうかを確認する、という反復ループが好きです。ある実行が役に立つかどうかを確認するために、私は次の wandb プロットを監視するのが好きです:

1. `val_bpb`（語彙サイズに依存しない bits per byte 単位での検証損失）を、`step`、`total_training_time`、`total_training_flops` の関数として。
2. `core_metric`（DCLM CORE スコア）
3. VRAM 使用率、`train/mfu`（モデル FLOPS 使用率）、`train/tok_per_sec`（学習スループット）

例は[こちら](https://github.com/karpathy/nanochat/pull/498#issuecomment-3850720044)を参照してください。

重要な点として、nanochat は単一の複雑さのダイヤル — トランスフォーマーの depth（深さ）— を中心に書かれ、設定されています。この 1 つの整数が、その他のすべてのハイパーパラメータ（トランスフォーマーの幅、ヘッド数、学習率の調整、学習ホライズン、重み減衰など）を自動的に決定し、学習されたモデルが compute optimal になるようにします。アイデアとしては、ユーザーはこれらを考えたり設定したりする必要がなく、単に `--depth` を使ってより小さい、またはより大きいモデルを要求するだけで、すべてが「ちゃんと動く」というものです。depth をスイープすることで、さまざまなサイズの compute optimal なモデルからなる nanochat ミニシリーズが得られます。GPT-2 相当の能力を持つモデル（現在最も関心が高いもの）は、現在のコードではおおよそ d24〜d26 の範囲にあたります。ただし、リポジトリへの変更候補は、すべての depth 設定で機能するほど原理的なものでなければなりません。

## CPU / MPS での実行

スクリプト [runs/runcpu.sh](runs/runcpu.sh) は、CPU や Apple Silicon で実行する非常にシンプルな例を示しています。学習対象の LLM を劇的に縮小して、数十分の学習という妥当な時間内に収まるようにしています。この方法では強い結果は得られません。

## 精度 / dtype

nanochat は `torch.amp.autocast` を使用しません。代わりに、精度は単一のグローバルな `COMPUTE_DTYPE`（`nanochat/common.py` で定義）を通じて明示的に管理されます。デフォルトでは、これはハードウェアに基づいて自動検出されます:

| ハードウェア | デフォルト dtype | 理由 |
|----------|--------------|-----|
| CUDA SM 80+ (A100, H100, ...) | `bfloat16` | ネイティブな bf16 テンソルコア |
| CUDA SM < 80 (V100, T4, ...) | `float32` | bf16 非対応。fp16 は `NANOCHAT_DTYPE=float16` で利用可能（GradScaler を使用） |
| CPU / MPS | `float32` | 低精度テンソルコアがない |

`NANOCHAT_DTYPE` 環境変数でデフォルトを上書きできます:

```bash
NANOCHAT_DTYPE=float32 python -m scripts.chat_cli -p "hello"   # force fp32
NANOCHAT_DTYPE=bfloat16 torchrun --nproc_per_node=8 -m scripts.base_train  # force bf16
```

仕組み: モデルの重みは fp32 で保存されます（オプティマイザの精度のため）が、カスタムの `Linear` レイヤーが forward pass 中にそれらを `COMPUTE_DTYPE` にキャストします。埋め込み（Embeddings）はメモリ節約のため直接 `COMPUTE_DTYPE` で保存されます。これにより autocast と同じ混合精度の恩恵を受けつつ、どの処理をどの精度で実行するかを完全に明示的に制御できます。

注: `float16` での学習は、勾配のアンダーフローを防ぐために `base_train.py` で自動的に `GradScaler` を有効にします。SFT もこれをサポートしますが、RL は現在サポートしていません。fp16 での推論はどこでも問題なく動作します。

## ガイド一覧

役立つ情報を含むかもしれないガイドをいくつか公開しています。新しい順に:

- [Feb 1 2026: Beating GPT-2 for <<$100: the nanochat journey](https://github.com/karpathy/nanochat/discussions/481)
- [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) は、最初の nanochat モデルミニシリーズを記録しています。
- nanochat に新しい能力を追加するには、[Guide: counting r in strawberry (and how to add abilities generally)](https://github.com/karpathy/nanochat/discussions/164) を参照してください。
- nanochat をカスタマイズするには、Discussions の [Guide: infusing identity to your nanochat](https://github.com/karpathy/nanochat/discussions/139) を参照してください。これは合成データ生成を通じて nanochat の個性をチューニングし、そのデータを SFT ステージに混ぜる方法を説明しています。
- [Oct 13 2025: original nanochat post](https://github.com/karpathy/nanochat/discussions/1) は nanochat を紹介していますが、今では一部に非推奨の情報が含まれており、モデルも現在の master より古い（結果が悪い）ものです。

## ファイル構成

### ルート直下のツリー図

```
.
├── LICENSE
├── README.md
├── dev
│   ├── gen_synthetic_data.py       # アイデンティティ用の合成データの例
│   ├── generate_logo.html
│   ├── nanochat.png
│   └── repackage_data_reference.py # 事前学習データのシャード生成
├── nanochat
│   ├── __init__.py                 # 空
│   ├── checkpoint_manager.py       # モデルのチェックポイントの保存/読み込み
│   ├── common.py                   # その他の小さなユーティリティ、便利機能
│   ├── core_eval.py                # ベースモデルの CORE スコアを評価（DCLM 論文）
│   ├── dataloader.py               # トークン化を行う分散データローダ
│   ├── dataset.py                  # 事前学習データのダウンロード/読み込みユーティリティ
│   ├── engine.py                   # KV キャッシュを使った効率的なモデル推論
│   ├── execution.py                # LLM が Python コードをツールとして実行できるようにする
│   ├── gpt.py                      # GPT の nn.Module トランスフォーマー
│   ├── logo.svg
│   ├── loss_eval.py                # 損失の代わりに bits per byte を評価
│   ├── optim.py                    # AdamW + Muon オプティマイザ、1GPU および分散
│   ├── report.py                   # nanochat レポート作成用のユーティリティ
│   ├── tokenizer.py                # GPT-4 スタイルの BPE トークナイザのラッパー
│   └── ui.html                     # nanochat フロントエンド用の HTML/CSS/JS
├── pyproject.toml
├── runs
│   ├── miniseries.sh               # ミニシリーズ学習スクリプト
│   ├── runcpu.sh                   # CPU/MPS での実行例（小規模）
│   ├── scaling_laws.sh             # スケーリング則の実験
│   └── speedrun.sh                 # 約 $100 の nanochat d20 を学習
├── scripts
│   ├── base_eval.py                # ベースモデル: CORE スコア、bits per byte、サンプル
│   ├── base_train.py               # ベースモデル: 学習
│   ├── chat_cli.py                 # チャットモデル: CLI で会話
│   ├── chat_eval.py                # チャットモデル: 評価タスク
│   ├── chat_rl.py                  # チャットモデル: 強化学習
│   ├── chat_sft.py                 # チャットモデル: SFT 学習
│   ├── chat_web.py                 # チャットモデル: WebUI で会話
│   ├── tok_eval.py                 # トークナイザ: 圧縮率を評価
│   └── tok_train.py                # トークナイザ: 学習
├── tasks
│   ├── arc.py                      # 多肢選択の科学問題
│   ├── common.py                   # TaskMixture | TaskSequence
│   ├── customjson.py               # 任意の jsonl 会話から Task を作成
│   ├── gsm8k.py                    # 8K 件の小学校算数問題
│   ├── humaneval.py                # 名前と異なり、シンプルな Python コーディングタスク
│   ├── mmlu.py                     # 幅広いトピックの多肢選択問題
│   ├── smoltalk.py                 # HF の SmolTalk を集約したデータセット
│   └── spellingbee.py              # モデルにスペル/文字数えを教えるタスク
├── tests
│   └── test_engine.py
└── uv.lock
```

### 各ディレクトリの関係性

```text
runs/
  └─ シェルスクリプトで学習パイプラインを起動
        │
        ▼
scripts/
  └─ 各ステージ（事前学習・SFT・RL・評価・推論）を実行
        │
        ├─ nanochat/ を import して使用
        │
        └─ tasks/ を import して使用

nanochat/
  └─ モデル・推論・最適化・データ読み込みなどの部品箱

tasks/
  └─ 学習・評価に使う問題集（データセット＋採点基準）
```

### `nanochat/` — コアライブラリ（部品箱）

| ファイル | 一言で言うと | やっていること |
|---|---|---|
| `gpt.py` | AI の脳みそ | 文章を読んで次の単語を予測する神経回路（GPT モデル）を定義。RoPE・QK Norm・GQA・Flash Attention 3 などを実装 |
| `engine.py` | AI の口 | KV キャッシュを使って学習済みモデルで高速に文章を生成する。Python REPL ツール呼び出しのステートマシンも管理 |
| `optim.py` | AI の勉強法 | 行列パラメータに Muon、埋め込み等に AdamW を使い分ける混合オプティマイザ（シングル GPU 版・分散版） |
| `tokenizer.py` | 翻訳機 | 人間の文章 ↔ 数字の列 に変換する BPE トークナイザ。会話フォーマットのレンダリングも担当 |
| `dataloader.py` | 教科書の配り係 | 事前学習データを GPU に効率よく渡す。Best-Fit パッキングで 100% トークン利用率を実現 |
| `dataset.py` | 教科書の倉庫 | 事前学習データ（ClimbMix-400B）の Parquet ファイルを管理・ダウンロードする |
| `checkpoint_manager.py` | セーブ係 | 学習の途中経過をファイルに保存・再開する。base/sft/rl の 3 ステージに対応 |
| `core_eval.py` | テスト採点係（基礎） | DCLM CORE ベンチマークでモデルの実力を測る |
| `loss_eval.py` | テスト採点係（圧縮率） | モデルが文章をどれだけ上手く予測できるか BPB（Bits Per Byte）で測る |
| `execution.py` | Python 実行係 | AI が書いた Python コードを安全に実行する（危険な操作はブロック） |
| `flash_attention.py` | 高速計算スイッチ | GPU の種類に応じて Flash Attention 3 と PyTorch SDPA を自動で切り替える |
| `fp8.py` | 省エネ計算係 | FP8 データ型で計算してメモリと速度を節約する（`Float8Linear`） |
| `common.py` | 共通道具箱 | GPU の種類の自動検出・分散学習の初期化など、どこからでも使う便利関数をまとめている |
| `report.py` | 通知表作成係 | 学習結果をまとめて Markdown レポートとして出力する |
| `ui.html` | チャット画面 | Web チャット UI の HTML/CSS/JS |

### `scripts/` — 実行スクリプト（実行ボタン）

| ファイル | 一言で言うと | やっていること |
|---|---|---|
| `tok_train.py` | 辞書を作る | 文章を数字に変換するための「辞書（トークナイザ）」を学習データから作る |
| `tok_eval.py` | 辞書の出来を確認する | 作った辞書が GPT-2・GPT-4 の辞書と比べてどれだけ効率よく文章を圧縮できるか調べる |
| `base_train.py` | 基礎学力をつける | 大量のテキストを読ませてモデルに「言語の基礎」を学ばせる（事前学習） |
| `base_eval.py` | 基礎学力テスト | 事前学習したモデルの実力を CORE スコア・BPB などで測る |
| `chat_sft.py` | 会話の練習をさせる | 「良い会話の例」を見せてモデルに会話の仕方を教える（SFT） |
| `chat_rl.py` | 正解したらご褒美 | 数学問題（GSM8K）を解かせて、正解したら報酬を与えてモデルを強化する（強化学習） |
| `chat_eval.py` | 会話力テスト | ARC・MMLU・GSM8K・HumanEval など 5 つのテストで会話モデルの実力を測る |
| `chat_cli.py` | コマンドラインでおしゃべり | ターミナルから直接 AI と会話できる |
| `chat_web.py` | Web でおしゃべり | ブラウザから AI と会話できる Web サーバーを立ち上げる（FastAPI + SSE） |

### `tasks/` — タスク定義（問題集）

| ファイル | 一言で言うと | やっていること |
|---|---|---|
| `common.py` | 問題集の共通ルール | 全ての問題集が守るべき共通の形（基底クラス `Task`・`TaskMixture`・`TaskSequence`）を定義 |
| `smoltalk.py` | 雑談練習帳 | 46 万件の日常会話データ。SFT の主な教材 |
| `mmlu.py` | 57 科目の一般常識テスト | 理科・歴史・法律など 57 分野の多肢選択問題（約 14 万問） |
| `gsm8k.py` | 算数ドリル | 8,000 問の文章題。Python コードで計算して答えを出す練習も含む |
| `arc.py` | 科学の選択問題 | 小中学生レベルの科学問題（Easy と Challenge の 2 段階） |
| `humaneval.py` | Python コーディングテスト | 164 問のプログラミング問題。実際にコードを動かして正誤を判定 |
| `spellingbee.py` | 文字数え・スペリング練習 | 「strawberry に r は何個？」のような問題。小さいモデルが苦手な文字レベルの理解を鍛える |
| `customjson.py` | 自作問題集の読み込み | JSONL ファイルに書いた自分だけの会話データを読み込める汎用ツール |

### `runs/` — 実行シェルスクリプト

| ファイル | 一言で言うと | やっていること |
|---|---|---|
| `speedrun.sh` | GPT-2 再現の一発実行 | トークナイザ学習〜事前学習〜SFT〜RL〜Web UI 起動まで全ステージを一括実行 |
| `miniseries.sh` | ミニシリーズ学習 | 複数の depth（モデルサイズ）を順番に学習してミニシリーズを構築 |
| `scaling_laws.sh` | スケーリング則の実験 | 様々なサイズのモデルを学習してスケーリング則を調べる |
| `runcpu.sh` | CPU/MPS での動作確認 | CPU や Apple Silicon で動く小さなモデルの学習例 |

### `dev/` — 開発補助スクリプト

| ファイル | 一言で言うと | やっていること |
|---|---|---|
| `gen_synthetic_data.py` | 合成データ生成の例 | アイデンティティ（自己紹介）用の合成会話データを生成するサンプル |
| `repackage_data_reference.py` | 事前学習データの再パッケージ | 事前学習データのシャードを生成するユーティリティ |
| `LEADERBOARD.md` | リーダーボード詳細 | リーダーボードの読み方・貢献方法のドキュメント |

## 作業別の参照先

- GPT-2 を再現したい場合: `runs/speedrun.sh`
- 事前学習を実行する場合: `scripts/base_train.py`、`nanochat/gpt.py`、`nanochat/dataloader.py`
- チャットモデルを SFT で学習する場合: `scripts/chat_sft.py`、`tasks/smoltalk.py`、`tasks/gsm8k.py`
- 強化学習で性能を上げる場合: `scripts/chat_rl.py`、`tasks/gsm8k.py`
- モデルを評価する場合: `scripts/base_eval.py`、`scripts/chat_eval.py`
- AI と会話する場合: `scripts/chat_cli.py`（CLI）、`scripts/chat_web.py`（Web UI）
- 新しいタスク・データセットを追加する場合: `tasks/common.py`（基底クラス）、`tasks/customjson.py`（JSONL 読み込み）
- モデルアーキテクチャを変更する場合: `nanochat/gpt.py`
- 推論エンジンを変更する場合: `nanochat/engine.py`
- チェックポイントを管理する場合: `nanochat/checkpoint_manager.py`
- トークナイザを学習・評価する場合: `scripts/tok_train.py`、`scripts/tok_eval.py`
- スケーリング則を調べる場合: `runs/scaling_laws.sh`、`runs/miniseries.sh`
- CPU / Apple Silicon で動かす場合: `runs/runcpu.sh`

## 注意点

- `runs/speedrun.sh` は 8XH100 GPU ノード向けに設計されています。シングル GPU で実行する場合は `torchrun` を省略してください（自動的に勾配累積に切り替わりますが、8 倍時間がかかります）。
- VRAM が 80GB 未満の GPU では OOM になる場合があります。`--device-batch-size` を 32 → 16 → 8 → 4 → 2 → 1 と下げて調整してください。
- `NANOCHAT_DTYPE` 環境変数で計算精度を上書きできます。デフォルトはハードウェアに応じて自動選択されます（A100/H100 → bfloat16、それ以外の CUDA → float32、CPU/MPS → float32）。
- `float16` で学習する場合は `GradScaler` が自動で有効になります（事前学習・SFT のみ。RL は現在 fp16 非対応）。
- PR を提出する際は、LLM が実質的に貢献した部分を開示してください（プロジェクトの AI ポリシー）。

## コントリビューション

nanochat の目標は、< $1000 ドルの予算でエンドツーエンドに扱えるマイクロモデルの最先端を改善することです。アクセシビリティは全体的なコストだけでなく、認知的な複雑さにも関わります。nanochat は、あらゆる設定が可能な LLM「フレームワーク」ではありません。巨大な設定オブジェクトも、モデルファクトリも、if-then-else の怪物もコードベースにはありません。これは、最初から最後まで実行して、会話できる ChatGPT モデルを生成するように設計された、単一でまとまりがあり、ミニマルで、読みやすく、ハッキングしやすく、最大限にフォークしやすい「強いベースライン」コードベースです。現在、個人的に最も興味深いのは、GPT-2 への到達時間（つまり CORE スコアを 0.256525 より上にすること）を短縮することです。現在これには約 3 時間かかりますが、事前学習ステージを改善することでさらに短縮できます。

現在の AI ポリシー: 開示。PR を提出する際は、LLM が実質的に貢献した部分、自分で書いていない部分、または完全には理解していない部分を申告してください。

## 謝辞

- nanochat という名前は、事前学習のみをカバーしていた私の以前のプロジェクト [nanoGPT](https://github.com/karpathy/nanoGPT) に由来しています。
- nanochat は、明確な指標とリーダーボードで nanoGPT リポジトリをゲーム化した [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) にも触発されており、その多くのアイデアと事前学習の一部の実装を借用しています。
- fineweb と smoltalk を提供してくれた [HuggingFace](https://huggingface.co/) に感謝します。
- このプロジェクトの開発に使用した計算リソースを提供してくれた [Lambda](https://lambda.ai/service/gpu-cloud) に感謝します。
- 助言・指導をくれた、LLM ささやきの達人 🧙‍♂️ Alec Radford に感謝します。
- nanochat の issue、pull request、discussion の管理を手伝ってくれたリポジトリの皇帝 Sofie [@svlandeg](https://github.com/svlandeg) に感謝します。

## 引用

研究で nanochat が役立った場合は、シンプルに次のように引用してください:

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that \$100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

## ライセンス

MIT
