# nanochat

![nanochat logo](dev/nanochat.png)
![scaling laws](dev/scaling_laws_jan26.png)

nanochat は、LLM を学習するための最もシンプルな実験用ハーネスです。単一の GPU ノード上で動作するように設計されており、コードは最小限でハック可能、そしてトークン化、事前学習、ファインチューニング、評価、推論、チャット UI といった LLM のすべての主要なステージを網羅しています。例えば、自分自身の GPT-2 相当の能力を持つ LLM（2019 年には学習に約 $43,000 かかったもの）をわずか $48（8XH100 GPU ノードで約 2 時間）で学習し、おなじみの ChatGPT のようなウェブ UI で対話することができます。スポットインスタンスを使えば、総コストは約 $15 にまで下がります。より一般的には、nanochat は `--depth`（GPT トランスフォーマーモデルの層数）というたった一つの複雑さのダイヤルを設定するだけで、コンピュート最適なモデルのミニシリーズ全体を学習できるように、すぐに使える形で構成されています（GPT-2 相当の能力はちょうど depth 26 あたりで実現されます）。その他のすべてのハイパーパラメータ（トランスフォーマーの幅、ヘッド数、学習率の調整、学習ホライズン、重み減衰など）は、自動的に最適な形で計算されます。

リポジトリに関する質問については、Devin/Cognition の [DeepWiki](https://deepwiki.com/karpathy/nanochat) を使ってリポジトリについて質問するか、[Discussions タブ](https://github.com/karpathy/nanochat/discussions)を利用するか、Discord の [#nanochat](https://discord.com/channels/1020383067459821711/1427295580895314031) チャンネルに来ることをおすすめします。

## Time-to-GPT-2 リーダーボード

現在、開発の主な焦点は、最も多くの計算量を必要とする事前学習ステージのチューニングにあります。modded-nanogpt リポジトリに触発され、進歩とコミュニティの協力を促すために、nanochat は「GPT-2 スピードラン」のリーダーボードを維持しています。これは、DCLM CORE スコアで測定される GPT-2 グレードの能力に nanochat モデルを学習させるのに必要な実時間（壁時計時間）です。[runs/speedrun.sh](runs/speedrun.sh) スクリプトは、常に GPT-2 グレードのモデルを学習して対話するための参照方法を反映しています。現在のリーダーボードは次のようになっています：

| # | 時間 | val_bpb | CORE | 説明 | 日付 | コミット | 貢献者 |
|---|-------------|---------|------|-------------|------|--------|--------------|
| 0 | 168 時間 | - | 0.2565 | オリジナルの OpenAI GPT-2 チェックポイント | 2019 | - | OpenAI |
| 1 | 3.04 | 0.74833 | 0.2585 | d24 ベースライン、やや過学習 | Jan 29 2026 | 348fbb3 | @karpathy |
| 2 | 2.91 | 0.74504 | 0.2578 | d26 やや学習不足 **+fp8** | Feb 2 2026 | a67eba3 | @karpathy |
| 3 | 2.76 | 0.74645 | 0.2602 | 総バッチサイズを 1M トークンに引き上げ | Feb 5 2026 | 2c062aa | @karpathy |
| 4 | 2.02 | 0.71854 | 0.2571 | データセットを NVIDIA ClimbMix に変更 | Mar 4 2026 | 324e69c | @ddudek @karpathy |
| 5 | 1.80 | 0.71808 | 0.2690 | autoresearch [round 1](https://x.com/karpathy/status/2031135152349524125) | Mar 9 2026 | 6ed7d1d | @karpathy |
| 6 | 1.65 | 0.71800 | 0.2626 | autoresearch round 2 | Mar 14 2026 | a825e63 | @karpathy |

私たちが最も重視する主要な指標は「time to GPT-2」、すなわち 8XH100 GPU ノード上で GPT-2 (1.6B) の CORE 指標を上回るのに必要な実時間（壁時計時間）です。GPT-2 の CORE スコアは 0.256525 です。2019 年には GPT-2 の学習に約 $43,000 かかったので、7 年間にわたるスタック全体の数多くの進歩のおかげで、今ではこれほど速く、しかも $100 をはるかに下回るコストで実現できるのは驚くべきことです（例えば現在の約 $3/GPU/時で、8XH100 ノードは約 $24/時なので、2 時間で約 $48）。

リーダーボードの解釈方法と貢献方法に関する詳しいドキュメントは [dev/LEADERBOARD.md](dev/LEADERBOARD.md) を参照してください。

## はじめに

### セットアップ

nanochat は依存関係の管理に [uv](https://docs.astral.sh/uv/) を使用します。インストール方法：

```bash
uv sync --extra gpu    # Use for CUDA (A100/H100/etc.)
uv sync --extra cpu    # (or) Use for CPU-only / MPS
source .venv/bin/activate
```

開発用（pytest、matplotlib、ipykernel、transformers などを追加します）：

```bash
uv sync --extra gpu --group dev
```

### GPT-2 を再現して対話する

最も楽しめるのは、自分自身の GPT-2 を学習させて対話することです。そのための全パイプラインは、単一のファイル [runs/speedrun.sh](runs/speedrun.sh) に含まれており、8XH100 GPU ノード上で実行するように設計されています。お気に入りのプロバイダーから新しい 8XH100 GPU ボックスを起動し（例えば私は [Lambda](https://lambda.ai/service/gpu-cloud) を使っていて気に入っています）、学習スクリプトを実行します：

```bash
bash runs/speedrun.sh
```

これは実行に約 3 時間かかるので、screen セッション内で行うとよいでしょう。完了したら、ChatGPT のようなウェブ UI を通じて対話できます。ここでも、ローカルの uv 仮想環境がアクティブであることを確認し（`source .venv/bin/activate` を実行）、サーブします：

```bash
python -m scripts.chat_web
```

そして表示された URL にアクセスします。正しくアクセスするように注意してください。例えば Lambda では、使用しているノードのパブリック IP に続けてポートを指定するので、例えば [http://209.20.xxx.xxx:8000/](http://209.20.xxx.xxx:8000/) のようになります。そして、いつも ChatGPT と話すように、あなたの LLM と話してみましょう！物語や詩を書かせてみてください。あなたが誰なのか尋ねて、ハルシネーションを見てみましょう。なぜ空が青いのか尋ねてみましょう。あるいはなぜ緑なのか。このスピードランは 4e19 FLOPs の能力モデルなので、幼稚園児と話しているような感じです :)。

---

<img width="2672" height="1520" alt="image" src="https://github.com/user-attachments/assets/ed39ddf8-2370-437a-bedc-0f39781e76b5" />

---

いくつか補足：

- このコードは Ampere の 8XA100 GPU ノードでも問題なく動作しますが、少し遅くなります。
- すべてのコードは `torchrun` を省略することで単一の GPU でも問題なく動作し、ほぼ同一の結果を生成します（コードは自動的に勾配累積に切り替わります）が、8 倍長く待つ必要があります。
- GPU が 80GB 未満の場合、ハイパーパラメータの一部を調整しないと OOM になったり VRAM が不足したりします。スクリプト内の `--device-batch-size` を探して、収まるまで減らしてください。例えば 32（デフォルト）から 16、8、4、2、あるいは 1 まで。それ以下にする場合は、もう少し自分が何をしているかを理解し、より創造的になる必要があります。
- ほとんどのコードはかなり素朴な PyTorch なので、それをサポートするもの（xpu、mps など）なら何でも動作するはずですが、私自身がこれらすべてのコードパスを試したわけではないので、鋭い角（落とし穴）があるかもしれません。

## 研究

研究者で nanochat の改善を手伝いたい場合、注目すべき 2 つのスクリプトは [runs/scaling_laws.sh](runs/scaling_laws.sh) と [runs/miniseries.sh](runs/miniseries.sh) です。関連ドキュメントは [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) を参照してください。手軽な実験（約 5 分の事前学習）には、12 層モデル（GPT-1 サイズ）を学習するのが私のお気に入りのスケールです。例えば次のようにします：

```
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth=12 \
    --run="d12" \
    --model-tag="d12" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \
```

これは wandb（run 名 "d12"）を使用し、CORE 指標を最後のステップでのみ実行し、中間チェックポイントのサンプリングと保存を行いません。私はコードの何かを変更して、d12（または d16 など）を再実行し、それが役立ったかどうかを確認する、という反復ループが好きです。実行が役立つかどうかを確認するために、私は wandb のプロットを監視するのが好きです：

1. `val_bpb`（語彙サイズに依存しないビット毎バイト単位の検証損失）を `step`、`total_training_time`、`total_training_flops` の関数として。
2. `core_metric`（DCLM CORE スコア）
3. VRAM 使用率、`train/mfu`（モデル FLOPS 使用率）、`train/tok_per_sec`（学習スループット）

例は[こちら](https://github.com/karpathy/nanochat/pull/498#issuecomment-3850720044)を参照してください。

注目すべき重要な点は、nanochat が複雑さのたった一つのダイヤル、すなわちトランスフォーマーの深さ（depth）を中心に書かれ構成されていることです。この単一の整数が、その他のすべてのハイパーパラメータ（トランスフォーマーの幅、ヘッド数、学習率の調整、学習ホライズン、重み減衰など）を自動的に決定するので、学習されたモデルはコンピュート最適な形で出てきます。その狙いは、ユーザーがこれらを考えたり設定したりする必要がなく、単に `--depth` を使ってより小さいまたはより大きいモデルを要求するだけで、すべてが「ちゃんと動く」というものです。深さを掃引することで、さまざまなサイズのコンピュート最適モデルからなる nanochat ミニシリーズを実現できます。GPT-2 相当の能力を持つモデル（現在最も関心が高いもの）は、現在のコードではちょうど d24-d26 あたりに位置します。しかし、リポジトリへの候補となる変更は、すべての depth の設定で機能するほど原則に基づいたものでなければなりません。

## CPU / MPS での実行

[runs/runcpu.sh](runs/runcpu.sh) スクリプトは、CPU または Apple Silicon 上での実行の非常にシンプルな例を示しています。学習される LLM を劇的に縮小して、数十分の学習という妥当な時間内に収まるようにします。この方法では強力な結果は得られません。

## 精度 / dtype

nanochat は `torch.amp.autocast` を使用しません。代わりに、精度は単一のグローバルな `COMPUTE_DTYPE`（`nanochat/common.py` で定義）を通じて明示的に管理されます。デフォルトでは、これはハードウェアに基づいて自動検出されます：

| ハードウェア | デフォルトの dtype | 理由 |
|----------|--------------|-----|
| CUDA SM 80+ (A100, H100, ...) | `bfloat16` | ネイティブの bf16 テンソルコア |
| CUDA SM < 80 (V100, T4, ...) | `float32` | bf16 なし。fp16 は `NANOCHAT_DTYPE=float16` で利用可能（GradScaler を使用） |
| CPU / MPS | `float32` | 低精度テンソルコアなし |

`NANOCHAT_DTYPE` 環境変数でデフォルトを上書きできます：

```bash
NANOCHAT_DTYPE=float32 python -m scripts.chat_cli -p "hello"   # force fp32
NANOCHAT_DTYPE=bfloat16 torchrun --nproc_per_node=8 -m scripts.base_train  # force bf16
```

仕組み：モデルの重みは fp32 で保存されますが（オプティマイザの精度のため）、私たちのカスタム `Linear` 層がフォワードパス中にそれらを `COMPUTE_DTYPE` にキャストします。埋め込みはメモリを節約するために `COMPUTE_DTYPE` で直接保存されます。これにより、autocast と同じ混合精度の利点が得られますが、どの処理をどの精度で実行するかを完全に明示的に制御できます。

注意：`float16` での学習は、勾配のアンダーフローを防ぐために `base_train.py` で自動的に `GradScaler` を有効にします。SFT もこれをサポートしますが、RL は現在サポートしていません。fp16 での推論はどこでも問題なく動作します。

## ガイド

役立つ情報が含まれているかもしれない多数のガイドを公開しています。新しい順に：

- [Feb 1 2026: Beating GPT-2 for <<$100: the nanochat journey](https://github.com/karpathy/nanochat/discussions/481)
- [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) は最初の nanochat モデルミニシリーズについて記載しています。
- nanochat に新しい能力を追加するには、[Guide: counting r in strawberry (and how to add abilities generally)](https://github.com/karpathy/nanochat/discussions/164) を参照してください。
- nanochat をカスタマイズするには、Discussions の [Guide: infusing identity to your nanochat](https://github.com/karpathy/nanochat/discussions/139) を参照してください。ここでは、合成データ生成とそのデータを SFT ステージに混ぜ込むことで、nanochat の個性をチューニングする方法を説明しています。
- [Oct 13 2025: original nanochat post](https://github.com/karpathy/nanochat/discussions/1) は nanochat を紹介していますが、現在では一部古い情報が含まれており、モデルも現在の master より大幅に古い（結果も劣る）ものです。

## ファイル構造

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
│   ├── checkpoint_manager.py       # モデルチェックポイントの保存/読み込み
│   ├── common.py                   # その他の小さなユーティリティ、生活の質の向上
│   ├── core_eval.py                # ベースモデルの CORE スコアを評価（DCLM 論文）
│   ├── dataloader.py               # トークン化する分散データローダー
│   ├── dataset.py                  # 事前学習データのダウンロード/読み込みユーティリティ
│   ├── engine.py                   # KV キャッシュを用いた効率的なモデル推論
│   ├── execution.py                # LLM がツールとして Python コードを実行できるようにする
│   ├── gpt.py                      # GPT nn.Module トランスフォーマー
│   ├── logo.svg
│   ├── loss_eval.py                # ビット毎バイトを評価（損失の代わりに）
│   ├── optim.py                    # AdamW + Muon オプティマイザ、1GPU および分散
│   ├── report.py                   # nanochat レポート作成用ユーティリティ
│   ├── tokenizer.py                # GPT-4 スタイルの BPE トークナイザーラッパー
│   └── ui.html                     # nanochat フロントエンド用の HTML/CSS/JS
├── pyproject.toml
├── runs
│   ├── miniseries.sh               # ミニシリーズ学習スクリプト
│   ├── runcpu.sh                   # CPU/MPS での実行方法の小さな例
│   ├── scaling_laws.sh             # スケーリング則の実験
│   └── speedrun.sh                 # 約 $100 の nanochat d20 を学習
├── scripts
│   ├── base_eval.py                # ベースモデル：CORE スコア、ビット毎バイト、サンプル
│   ├── base_train.py               # ベースモデル：学習
│   ├── chat_cli.py                 # チャットモデル：CLI で対話
│   ├── chat_eval.py                # チャットモデル：タスクの評価
│   ├── chat_rl.py                  # チャットモデル：強化学習
│   ├── chat_sft.py                 # チャットモデル：SFT 学習
│   ├── chat_web.py                 # チャットモデル：WebUI で対話
│   ├── tok_eval.py                 # トークナイザー：圧縮率の評価
│   └── tok_train.py                # トークナイザー：学習
├── tasks
│   ├── arc.py                      # 多肢選択式の科学問題
│   ├── common.py                   # TaskMixture | TaskSequence
│   ├── customjson.py               # 任意の jsonl 会話から Task を作成
│   ├── gsm8k.py                    # 8K の小学校算数問題
│   ├── humaneval.py                # 名前は誤称；シンプルな Python コーディングタスク
│   ├── mmlu.py                     # 多肢選択式問題、幅広いトピック
│   ├── smoltalk.py                 # HF の SmolTalk を集約したデータセット
│   └── spellingbee.py              # モデルに綴り/文字数えを教えるタスク
├── tests
│   └── test_engine.py
└── uv.lock
```

## 貢献

nanochat の目標は、$1000 ドル未満の予算でエンドツーエンドに扱えるアクセスしやすいマイクロモデルの最先端を改善することです。アクセスしやすさとは、全体的なコストのことでもありますが、認知的な複雑さのことでもあります。nanochat は徹底的に構成可能な LLM「フレームワーク」ではありません。コードベースには巨大な設定オブジェクトも、モデルファクトリも、if-then-else の怪物もありません。それは、最初から最後まで実行して、あなたが対話できる ChatGPT モデルを生成するように設計された、単一の、まとまりのある、最小限で、読みやすく、ハック可能で、最大限にフォークしやすい「強力なベースライン」コードベースです。現在、個人的に最も興味深いのは、GPT-2 までのレイテンシ（すなわち CORE スコアを 0.256525 より上げること）を高速化することです。現在これには約 3 時間かかりますが、事前学習ステージを改善することで、さらに改善できます。

現在の AI ポリシー：開示。PR を提出する際は、LLM が実質的に貢献した部分、および自分で書いていない、または完全には理解していない部分を申告してください。

## 謝辞

- 名前（nanochat）は、事前学習のみを扱っていた私の以前のプロジェクト [nanoGPT](https://github.com/karpathy/nanoGPT) に由来しています。
- nanochat はまた、nanoGPT リポジトリを明確な指標とリーダーボードでゲーム化した [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) にも触発されており、その多くのアイデアと事前学習用の一部の実装を借用しています。
- fineweb と smoltalk を提供してくれた [HuggingFace](https://huggingface.co/) に感謝します。
- このプロジェクトの開発に使用した計算リソースを提供してくれた [Lambda](https://lambda.ai/service/gpu-cloud) に感謝します。
- LLM の達人 🧙‍♂️ Alec Radford のアドバイス/指導に感謝します。
- nanochat の issue、プルリクエスト、ディスカッションの管理を手伝ってくれたリポジトリの皇帝 Sofie [@svlandeg](https://github.com/svlandeg) に感謝します。

## 引用

nanochat が研究に役立った場合は、単に次のように引用してください：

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
