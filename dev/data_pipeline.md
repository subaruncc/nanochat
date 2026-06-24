# データパイプライン解説: トークナイザーとデータローダー

本資料は nanochat の事前学習(およびSFT)におけるデータ処理フローを、実装に即して解説するものです。対象とするコードは以下です。

- `nanochat/tokenizer.py` — トークナイザー(テキスト → トークンID)
- `nanochat/dataset.py` — Parquetシャードの読み出しとダウンロード
- `nanochat/dataloader.py` — 学習バッチの生成(BOS-aligned Best-Fit パッキング)
- `scripts/tok_train.py` — トークナイザーの学習スクリプト
- `scripts/base_train.py` — 事前学習(pretraining)ループ
- `scripts/chat_sft.py` — 教師ありファインチューニング(SFT)

---

## 1. 全体像

事前学習データは HuggingFace 上にホストされた Parquet シャード(ClimbMix-400B)として配布されます。これをトークナイザーがトークンIDの列に変換し、データローダーが固定形状の学習バッチ `(B, T)` に詰め込んで学習ループへ供給します。

```mermaid
flowchart TD
    A["事前学習データ (Parquetシャード)\nkarpathy/climbmix-400b-shuffle"] --> B["nanochat/dataset.py\nparquets_iter_batched()\nrow_group単位で text 列を読み出し"]
    B --> C["nanochat/tokenizer.py\nRustBPETokenizer.encode()\nテキスト → トークンID (BOSをprepend)"]
    C --> D["nanochat/dataloader.py\nBest-Fitパッキングで (B, T) バッチを生成"]
    D --> E["scripts/base_train.py\n学習ループ (prefetchしながら forward/backward)"]

    F["scripts/tok_train.py\ntext_iterator() でコーパスを供給"] --> G["RustBPETokenizer.train_from_iterator()\nrustbpeで学習 → tiktokenで推論"]
    B --> F
    G -.->|"tokenizer.pkl / token_bytes.pt を保存"| C

    H["tasks/ (SmolTalk, MMLU, GSM8K ...)\n会話データ"] --> I["render_conversation()\n会話 → ids + mask"]
    I --> J["scripts/chat_sft.py\nsft_data_generator_bos_bestfit()\ncropではなくpaddingでパッキング"]
```

ポイントは、

- 事前学習では「テキスト文書」を `RustBPETokenizer.encode()` でトークン化し、Best-Fit でパッキング(`nanochat/dataloader.py`)。
- トークナイザー自身も同じ Parquet データから学習される(`scripts/tok_train.py`)。
- SFT では「会話」を `render_conversation()` でトークン化し、crop ではなく padding でパッキング(`scripts/chat_sft.py`)。

---

## 2. トークナイザー (`nanochat/tokenizer.py`)

### 2.1 基本方針: 2つの実装

GPT-4 スタイルの BPE トークナイザーが2実装用意されています。

- **`RustBPETokenizer`(デフォルト)**: 学習は `rustbpe`、推論は `tiktoken` を使う組み合わせ。`get_tokenizer()` がこのクラスの `from_directory()` を呼ぶため、実運用ではこちらが使われます(`tokenizer.py` 末尾)。
- **`HuggingFaceTokenizer`**: HuggingFace `tokenizers` を薄くラップしたもの。学習・推論の両方に対応しますが、扱いがやや煩雑(コメント "really confusing")。`train_from_iterator()` で `BPE(byte_fallback=True)` モデルと GPT-4 風 pre-tokenizer / ByteLevel デコーダを構成します。

`RustBPETokenizer.train_from_iterator()` の流れ:

1. `rustbpe.Tokenizer()` を `SPLIT_PATTERN` 付きで学習(特殊トークン分を引いた `vocab_size_no_special` で学習。最低256が必要)。
2. 学習結果の `mergeable_ranks`(bytes → rank)とパターンを取り出し、特殊トークンを `tokens_offset` 以降に割り当て。
3. それらを使って推論用の `tiktoken.Encoding` を構築する。

### 2.2 特殊トークンと分割パターン

`SPECIAL_TOKENS` は文書/会話の区切りに使う特殊トークン群です。

- `<|bos|>` — すべての文書の先頭に付く Beginning of Sequence トークン(文書区切り)。
- 以下はファインチューニングで会話をレンダリングする際のみ使用: `<|user_start|>`, `<|user_end|>`, `<|assistant_start|>`, `<|assistant_end|>`, `<|python_start|>`, `<|python_end|>`(REPLツール呼び出し), `<|output_start|>`, `<|output_end|>`(REPL出力)。

`SPLIT_PATTERN` は GPT-4 の正規表現をベースにしつつ、**数字の扱いを `\p{N}{1,3}` から `\p{N}{1,2}` に変更**しています。小さい vocab サイズで数字にトークンを「浪費」しすぎないようにするためで、コメントによると 32K vocab では2桁が最適(`dev/LOG.md` の 2026-01-13 のエントリでも検証済み)。

### 2.3 学習の流れ (`scripts/tok_train.py`)

1. **`text_iterator()`**: `parquets_iter_batched(split="train")` でバッチを取得し、各文書を `--doc-cap`(デフォルト1万文字)で切り詰めながら1文書ずつ yield。累計文字数が `--max-chars`(デフォルト20億)を超えたら停止。
2. **`RustBPETokenizer.train_from_iterator(text_iter, vocab_size)`** で学習(デフォルト `vocab_size=32768`)。
3. `tokenizer.save(tokenizer_dir)` で `tokenizer.pkl`(tiktoken の Encoding を pickle)を保存。
4. **`token_bytes.pt` の保存**: 各トークンIDが UTF-8 で何バイトに相当するかのテーブルを作り、`torch.save` で保存。特殊トークンは 0 バイト扱い。これは vocab サイズに依存しない損失指標である **bits per byte (bpb)** の評価に使われ、`get_token_bytes()` で読み戻されます。

### 2.4 `encode` の処理

`RustBPETokenizer.encode(text, prepend=None, append=None, num_threads=8)`:

- `text` は **文字列でもリストでも可**。リストの場合は `enc.encode_ordinary_batch(..., num_threads=...)` で**バッチ並列**にエンコードする。
- `prepend` / `append` は特殊トークン名(文字列)でもトークンID(int)でも指定でき、各列の先頭/末尾に挿入される。データローダーは `prepend=bos_token` を指定して各文書の先頭に BOS を付ける。

`HuggingFaceTokenizer.encode()` も同じインターフェース(`_encode_one` をリスト要素ごとに適用)を提供します。

### 2.5 `render_conversation` と mask の意味

`render_conversation(conversation, max_tokens=2048)` は1つの会話を `(ids, mask)` にレンダリングします。`mask` は **アシスタントが学習対象とすべきトークンで 1、それ以外で 0** です。

- 先頭が system メッセージの場合は次の user メッセージへ結合する。
- 先頭に `<|bos|>`(mask=0)を置き、user/assistant が交互に来ることを assert で検証。
- user メッセージ: `<|user_start|>` … 本文 … `<|user_end|>` をすべて **mask=0**(損失に寄与しない)。
- assistant メッセージ: `<|assistant_start|>` は mask=0 だが、本文と `<|assistant_end|>` は **mask=1**(学習対象)。
- assistant の content がリスト(ツール使用)の場合: `text` パートは mask=1、`python` パート(`<|python_start|>`〜`<|python_end|>`)も mask=1、`python_output` パート(`<|output_start|>`〜`<|output_end|>`)は **mask=0**(出力は推論時に Python が生成するため学習しない)。
- 最後に `max_tokens` で切り詰める(OOM 防止)。

関連して `render_for_completion()` は RL 用に末尾のアシスタント発話を取り除き `<|assistant_start|>` を付けて補完を促すレンダリングを行います。

---

## 3. データセット読み出し (`nanochat/dataset.py`)

- **オンデマンドダウンロード**: 事前学習データは `karpathy/climbmix-400b-shuffle`(`BASE_URL`)から取得。`shard_{index:05d}.parquet` 形式で、最終シャードは `shard_06542.parquet`(`MAX_SHARD=6542`)。`download_single_file()` が指数バックオフ付き(最大5回)で `.tmp` に書いてから rename。`python -m nanochat.dataset -n 170` のように `-n` で取得するtrainシャード数を指定でき、検証用シャード(最終シャード)は常にダウンロードされる。
- **`parquets_iter_batched(split, start=0, step=1)`**: Parquet を **row_group 単位**でまとめて読み出し、`text` 列を `to_pylist()` して yield する(効率のためバッチ読み)。
  - **train/val 分割**: `list_parquet_files()` で得たファイル一覧のうち、最後のファイルを val、それ以外を train とする(`parquet_paths[:-1]` / `parquet_paths[-1:]`)。
  - **DDP シャーディング**: `start=rank, step=world_size` で row_group をスキップすることで、各ランクが別々のデータを読む。
- 旧データセット(FineWeb-EDU、`base_data/`)からの移行のため、新ディレクトリ `base_data_climbmix/` が無い場合に警告して旧ディレクトリへフォールバックするレガシー対応コードがあります。

---

## 4. データローダー (`nanochat/dataloader.py`)

### 4.1 BOS-aligned 設計の目的

元のデータローダーはトークンをフラットなバッファに流し込んで reshape していたため、一部の行が文書の途中(BOSなし)から始まり、モデルを混乱させ得ました。**BOS-aligned 設計では各行が必ず BOS から始まる**ように文書を詰め込みます。これにより、すべてのトークンが行内の BOS を参照でき、文書の完全な文脈の上で予測できます(混乱するトークンが減る)。

代償として、行に収まらない文書を **crop(切り捨て)** するためトークンを捨てます(T=2048 で約35%)。データが極端に少なく文書が長い場合は元実装へのフォールバックが案内されています。

### 4.2 `_document_batches` — 無限イテレータ

`_document_batches(split, resume_state_dict, tokenizer_batch_size)` は文書(テキスト文字列)のバッチを**無限に** yield します。各 yield は `(text_batch, (pq_idx, rg_idx, epoch))`。

- **DDP シャーディング**: 各ランクは `rg_idx = ddp_rank` から開始し、`rg_idx += ddp_world_size` で row_group を飛ばし読みする。
- **レジューム**: `resume_state_dict` の `pq_idx` / `rg_idx` / `epoch` から再開する。再開時は `base_idx = resume_rg_idx // ddp_world_size` を 1 つ進めてから `* ddp_world_size + ddp_rank` を計算し、再開直後にデータを重複させないようにする。
- **マルチエポック**: 外側の `while True` で全シャードを走り切ったら `epoch += 1` して最初から繰り返す(無限生成)。

### 4.3 `tokenizing_distributed_data_loader_with_state_bos_bestfit` — Best-Fit パッキング

メインのローダーです。`row_capacity = T + 1`(入力とターゲットを1つずらして作るため +1)の行を `B` 行ぶん埋めます。各行のアルゴリズム:

1. バッファ内の文書から、**残り容量に収まる最大の文書**を選んで詰める(`best_idx`/`best_len` の線形探索)。
2. 収まる文書が無くなるまで 1 を繰り返す。
3. **どれも収まらなくなったら、バッファ内で最短の文書を crop** して残りをちょうど埋める(`doc[:remaining]`)。

この「収まる中で最大」を選ぶ方式により、行末で長い文書を不運に切ってしまう無駄を減らします。バッファは `refill_buffer()` が `tokenizer.encode(doc_batch, prepend=bos_token, ...)` で BOS 付きトークン列に変換しながら `buffer_size`(デフォルト1000)まで補充します。

特性: **各行は必ず BOS で始まり、padding が無く 100% 利用率**(全トークンが学習対象)。代わりに約35%のトークンが crop で捨てられます。

### 4.4 効率的な GPU 転送

毎ステップの Python オブジェクト生成と複数回の HtoD 転送を避けるため、バッファを **一度だけ事前確保**します(レイアウトは `[inputs (B*T) | targets (B*T)]`)。

- `row_buffer (B, T+1)`: Python リストを作らず行を組み立てる作業領域。
- `cpu_buffer (2*B*T)`: **pinned memory**(`pin_memory=use_cuda`)のステージング領域。`cpu_inputs = row_buffer[:, :-1]`、`cpu_targets = row_buffer[:, 1:]` を `copy_` で詰める。
- `gpu_buffer (2*B*T)`: デバイス上の永続バッファ。`gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)` の **単一 HtoD 転送**で送り、`inputs` / `targets` のビューを yield する。

`tokenizing_distributed_data_loader_bos_bestfit()` は同じものから `state_dict` を省いて `(inputs, targets)` のみ yield する薄いラッパーです。

### 4.5 設計背景 (`dev/LOG.md`)

`dev/LOG.md`(2026-01-13「BOS-Aligned Dataloader with Bin Packing」)に経緯があります。素朴な Greedy-Crop では T=2048 で **39.4%** のトークンが crop されていました(理論最小は T+1 を超える長文書由来の 22.9%、残り ~16.5% は行末での「不運な」crop)。BestFit-Crop を採用することで、100% 利用率(padding なし)を保ったまま crop を **34.6%** まで削減しました(相対で約12%改善)。

---

## 5. 学習ループでの利用 (`scripts/base_train.py`)

ローダーの初期化とプリフェッチは次のように行われます(該当箇所付近)。

- 初期化: `train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="train", device=device, resume_state_dict=dataloader_resume_state_dict)`。検証用は `tokenizing_distributed_data_loader_bos_bestfit(...)` を返す `build_val_loader`。
- 最初のバッチを先読み: `x, y, dataloader_state_dict = next(train_loader)`(学習開始前にロードを開始)。
- **プリフェッチ**: 勾配累積ループの中で `loss.backward()` の直後に `x, y, dataloader_state_dict = next(train_loader)` を呼び、**GPU が forward/backward 中に次バッチを準備**する。
- `dataloader_state_dict`(`pq_idx` / `rg_idx` / `epoch`)はチェックポイントの `dataloader_state_dict` に保存され、レジューム時に渡されます。ログにも epoch / pq / rg として表示されます。

---

## 6. SFT 向け派生 (`scripts/chat_sft.py`)

SFT では事前学習用ローダーと似た Best-Fit パッキングを使いますが、**crop ではなく padding** する点が決定的に異なります(`sft_data_generator_bos_bestfit`)。

- 入力は文書ではなく**会話**で、`tokenizer.render_conversation(conversation)` から `(ids, mask)` を得てバッファ(`conv_buffer`)に貯める。`cursor`/`consumed` は `ddp_rank` 始まり・`ddp_world_size` 刻みで DDP 分散する。
- 各行: 残り容量に収まる最大の会話を詰めていき、**どれも収まらなくなったら crop せず BOS で padding** して行を満たす(`row.extend([bos_token] * remaining)`)。これによりトークンを一切捨てない。会話は平均的に短いため crop 方式でも無駄は少ない(`dev/LOG.md` では約3.3%)が、SFT では損失の正しさのため padding を選ぶ。
- **損失からの除外(targets=-1)**:
  - `render_conversation` の `mask` を targets に合わせて1つシフトし(`mask[:, 1:]`)、**mask=0 の位置の targets を -1 に設定**する(`targets[mask_targets == 0] = -1`)。-1 は cross-entropy の `ignore_index`。これにより、user 発話・BOS・特殊トークン・ツール出力は損失に寄与せず、アシスタントの補完のみが学習される。
  - さらに **padding 位置の targets も -1 に設定**する(`row_lengths` で各行の実コンテンツ長を追跡し、`targets[i, content_len-1:] = -1`)。

学習ループでは `x, y = next(train_loader)` でプリフェッチし、`num_iterations` 未指定時は `consumed >= dataset_size` で `last_step` を立ててエポック終端を検出します(DDP では `last_step` を `all_reduce(MAX)` で同期)。

---

## 7. まとめ

- **データセット (`dataset.py`)**: ClimbMix-400B の Parquet を row_group 単位で読み、最終シャードを val、残りを train とし、DDP では `start=rank, step=world_size` でシャーディングする。
- **トークナイザー (`tokenizer.py`)**: デフォルトは rustbpe 学習 + tiktoken 推論の `RustBPETokenizer`。`SPLIT_PATTERN` は数字を `\p{N}{1,2}` に変更。`encode` は文字列/リスト両対応でバッチ並列・prepend/append に対応。会話は `render_conversation` で `(ids, mask)` にレンダリングし、mask=1 がアシスタントの学習対象。
- **データローダー (`dataloader.py`)**: BOS-aligned + Best-Fit パッキングで、各行を必ず BOS から始め、100% 利用率(padding なし)を保ちつつ crop を 39.4%→34.6% に削減。事前確保バッファ + pinned CPU + 単一 HtoD 転送で効率的に GPU へ送る。
- **事前学習 (`base_train.py`)**: ローダーを初期化して最初のバッチを先読みし、backward 中に次バッチをプリフェッチ。ローダー状態をチェックポイントに保存してレジューム可能。
- **SFT (`chat_sft.py`)**: 会話単位の Best-Fit パッキングだが crop ではなく BOS padding を使い、mask=0 と padding 位置を targets=-1 として損失から除外する。
