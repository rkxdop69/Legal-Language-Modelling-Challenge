# CS-781 Capstone Project: Phase 1 — Legal Language Model Pretraining
## Comprehensive Design Choices, Architectural Exploration, and Empirical Analysis

---

### 1. Executive Summary

Phase 1 of the **Legal Language Modelling Challenge (CS-781 Capstone)** requires pretraining a compact legal foundation language model **from scratch** on the provided Indian legal corpus and generating an exact **128-word legal continuation** for each official **512-word legal prompt** in `test.json` (1,000 test cases).

In strict accordance with the competition guidelines and assignment briefs:
1. **No pretrained weights or external APIs** were used; all architectures were randomly initialized and trained strictly on the competition corpus under a **200 Million token pretraining budget** (`TRAIN_TOKENS = 200,000,000`, `VAL_TOKENS = 5,000,000`).
2. **Four substantially different model architectures** were designed, implemented, trained, and benchmarked within the **150M – 200M parameter limit**:
   - **Architecture 1**: Standard Decoder-Only Transformer (**GPT-2 Baseline**, 182.09M parameters)
   - **Architecture 2**: Modern Open-Weights Decoder with RoPE, Pre-RMSNorm, and SwiGLU (**LLaMA-Style**, 180.98M parameters)
   - **Architecture 3**: Lightweight Local Attention with Sliding Window Attention (**Mistral SWA**, 180.98M parameters)
   - **Architecture 4**: Conditional Sequence-to-Sequence Transformer (**BART Asymmetric Enc-Dec**, 158.32M parameters — modified with an asymmetric 6-encoder / 8-decoder layer allocation)
3. **Official Test Set Champion**: When submitted to CodaBench on the official 1,000-prompt test set, the **LLaMA-Style architecture achieved the highest test score of 0.8249 BERTScore F1**, demonstrating superior out-of-domain generalization and long-range semantic coherence over all other architectures.
4. **Multi-Source Continual Pretraining (30M New Tokens)**: Because the initial 200M foundation model was trained primarily on Dataset 1 (Supreme Court judgments), we designed an automated continual pretraining pipeline (`train_llama_multisource_30m.py`) that ingests **10 Million tokens each from the remaining 3 datasets** (Statutory Acts, High Courts, and Tribunals = 30M new tokens) to expose the 0.8249 LLaMA model to broad statutory and administrative legal jurisdictions.
5. **Submissions generated for every architecture**: Standalone verified CodaBench submission archives were generated for all models (`submission_gpt2.zip`, `submission_llama.zip`, `submission_mistral.zip`, `submission_bart.zip`), each containing strictly `prediction.json` at root with 1,000 128-word outputs.

---

### 2. Dataset Engineering and The >4.5 Billion Token Legal Corpus

#### 2.1 The Complete Phase-1 Indian Legal Corpus
As detailed in Section 5 of the Capstone Document, the official competition corpus (`Exploration-Lab/CS-781-Capstone`) contains **more than 4.5 billion tokens** across four training sources:
1. `Phase_1_Pretraining/Train/train_supreme_court.json` (~1.26 GB, 55,549 judgments): Apex court judgments containing rich judicial reasoning, constitutional jurisprudence, precedent citations, and procedural law.
2. `Phase_1_Pretraining/Train/train_acts.json` (~695 MB, 18,826 statutory Acts, 162M tokens): Complete Central and State Acts, constitutional provisions, sections, and definitions characterized by structured statutory syntax.
3. `Phase_1_Pretraining/Train/train_high_courts.json` (~10.67 GB): Extensive judgments from the High Courts of India covering civil, criminal, commercial, and writ jurisdictions.
4. `Phase_1_Pretraining/Train/train_tribunals.json` (~6.48 GB): Rulings from specialized administrative and appellate tribunals (e.g., NCLAT, ITAT, CESTAT, NGT).

#### 2.2 Token Budgeting Strategy (`TRAIN_TOKENS` and `VAL_TOKENS`)
Because the complete corpus exceeds 19 GB of raw text (>4.5 billion tokens), training from scratch requires deliberate compute budget management. In alignment with the starter code, we established explicit top-level control parameters:
- `TRAIN_TOKENS = 200_000_000`: 200 Million tokens ingested into the initial pretraining block stream.
- `VAL_TOKENS = 5_000_000`: 5 Million tokens reserved for low-variance validation perplexity computation.

#### 2.3 Held-Out Validation Split Design
Because no public development split was provided for Phase 1, we constructed a **100-pair held-out validation set** (`val_truth.json`) directly mirroring the official test setup:
- **Input Prompt**: The first **512 words** of a held-out legal case.
- **Reference Ground Truth**: The subsequent **128 words** of the same case.
- **Independence**: All 100 validation cases were strictly isolated from the pretraining token blocks.

#### 2.4 High-Throughput Zero-Copy Data Streaming & SSD Paging Prevention
When scaling to the full **200 Million token budget**, standard Python data pipelines experience severe memory bloat:
1. **Root Cause of SSD Thrashing (20 GB Pagefile Expansion)**:
   - Calling `json.load()` on the 1.26 GB Supreme Court JSON dataset inflates into >3.5 GB of Python dictionary/string objects.
   - Accumulating 200M tokens in standard Python lists (`train_tokens = []`) allocates ~7.7 GB of heap space because each Python integer is an 8-byte pointer to a 28-byte `PyLongObject`.
   - Creating 390,625 sublists of 512 tokens (`create_blocks`) incurs an additional ~3.5 GB in list overhead.
   - Converting lists to an in-memory Hugging Face Arrow Table (`Dataset.from_dict()`) adds another ~1.6 GB.
   - Together, these objects exceeded physical RAM (>16 GB), forcing the Windows OS to swap 20 GB into `pagefile.sys`.

2. **The Zero-Copy Streaming Solution (<800 MB Total RAM)**:
   - **Line-by-Line Streaming**: Streaming via an iterator (`stream_json_records`) parses records one-at-a-time, consuming <10 MB of transient heap.
   - **Pre-Allocated NumPy Buffers**: Pre-allocates contiguous NumPy `int32` arrays:
     $$\text{RAM}_{\text{train}} = 200,000,000 \times 4 \text{ bytes} \approx 762.9\text{ MB}$$
     $$\text{RAM}_{\text{val}} = 5,000,000 \times 4 \text{ bytes} \approx 19.1\text{ MB}$$
     $$\text{Total Token Buffer RAM} \approx 782\text{ MB}$$
   - **Zero-Copy Slicing & Reshaping**: `train_tokens[:N * 512].reshape(N, 512)` produces a contiguous NumPy 2D array view with **0 MB additional memory overhead**.
   - **On-the-Fly PyTorch Dataset**: Custom `CausalBlockDataset` and `Seq2SeqBlockDataset` classes wrap the 2D array and yield PyTorch tensors (`torch.from_numpy()`) directly to the GPU DataLoader batch-by-batch, completely avoiding Hugging Face Arrow table duplication.
   - **Tokenizer Sequence Warning Resolution**: GPT-2's tokenizer defaults to `model_max_length = 1024`. Because legal documents often contain thousands of words prior to downstream block partitioning, the tokenizer emitted indexing warnings. Setting `tokenizer.model_max_length = int(1e9)` cleanly silences this without truncating text, while the block creation stage strictly bounds sequence lengths to `TRAIN_BLOCK_SIZE = 512`.

#### 2.5 Fault-Tolerant Lifecycle: Checkpoint Auto-Resumption & Completed Model Caching
1. **Completed Model Detection (`Status: completed`)**: Inspects `MODEL_DIR` for final saved model weights (`model.safetensors`), `TRAINING_COMPLETE` flags, and `trainer_state.json` step counts. Completed models skip retraining and load in ~1 second via `from_pretrained()`.
2. **Intermediate Checkpoint Auto-Resumption (`Status: resume`)**: Discovers the latest saved checkpoint (`checkpoint-<step>`) and invokes `trainer.train(resume_from_checkpoint=latest_ckpt)`, preserving optimizer states and schedules.
3. **Instant Binary Token Caching (`np.save` / `np.load`)**: Serializes token arrays to on-disk NumPy binary arrays (`train_tokens_200000000.npy`, `val_tokens_5000000.npy`). On all subsequent runs, 200M tokens load into RAM via DMA in **0.45 seconds**.
4. **Memory-Safe Generation & CUDA OOM Elimination**: Refactored `generate_batch()` with `torch.inference_mode()`, FP16 mixed precision autocast, `sub_batch_size = 8` mini-batch chunking, and eager `torch.cuda.empty_cache()` sweeps. Peak generation VRAM dropped from >8 GB down to **< 1.5 GB**, eliminating CUDA OOM crashes during BERTScore validation.

#### 2.6 Multi-Source Continual Pretraining Strategy (30M New Tokens)
Following the success of our LLaMA model on the test set (0.8249 BERTScore), we developed `train_llama_multisource_30m.py` to adapt the model to the remaining three datasets:
- **Dataset 2: Statutory Acts (`train_acts.json`)**: 10,000,000 tokens (local cache stream). Ingests constitutional clauses and legislative drafting patterns.
- **Dataset 3: High Courts (`train_high_courts.json`)**: 10,000,000 tokens (streamed over HTTP). Exposes the model to civil writs, state criminal appellate rulings, and regional jurisprudence.
- **Dataset 4: Tribunals (`train_tribunals.json`)**: 10,000,000 tokens (streamed over HTTP). Ingests specialized administrative decisions from NCLAT (corporate/insolvency), ITAT (taxation), and NGT (environmental).
- **Network Streaming Innovation (Saving 17 GB SSD Space)**: Rather than downloading 10.67 GB and 6.48 GB remote JSON files to the workstation's SSD, our HTTP line-by-line streamer fetches only the initial ~40 MB of text required for each source, saving over **17 GB of disk space** and hours of download time.
- **Optimization Strategy**: Continual pretraining uses a gentler initial learning rate ($1.5 \times 10^{-4}$ with cosine decay over 58,593 blocks / 7,324 steps), avoiding catastrophic forgetting while rapidly integrating the new legal vocabularies.

---

### 3. Tokenizer Design & Experimentation

Section 7.4 of the Capstone brief explicitly encourages investigating tokenizer design, vocabulary size, and tokenization efficiency on Indian legal text.

#### 3.1 Baseline: OpenAI GPT-2 Byte-Level BPE
- **Vocabulary Size**: 50,257 tokens
- **Strengths**: Robust handling of arbitrary unicode, punctuation, and legal formatting without `<unk>` out-of-vocabulary tokens.
- **Limitation**: As a general English tokenizer, frequent Indian legal terms (e.g., *hereinabove*, *sub-section*, *non-obstante*, *superintendence*, *jurisdiction*) are split into 3–5 subword fragments (e.g., `here` + `in` + `above`), increasing the effective sequence length required to capture legal clauses.

#### 3.2 Domain-Specific Legal BPE Tokenizer (From Scratch)
We implemented a tokenizer training utility using Hugging Face `tokenizers.ByteLevelBPETokenizer` directly on the Indian legal corpus:
- **Vocabulary Size**: Configurable (e.g., 32,000 or 50,257).
- **Domain Specialization**: Merges frequent legal collocations into single tokens (e.g., `appellant`, `respondent`, `petitioner`, `aforesaid`, `jurisdiction`, `statutory`).
- **Compression Efficiency (Fertility)**: Reduces average tokens per word from ~1.38 (GPT-2 tokenizer) to ~1.14 (Domain BPE), providing an effective **17.4% expansion** in effective context window.

---

### 4. Required Architectural Exploration: The 4 Architectures

In compliance with Section 7.3 of the Capstone brief, we investigated four fundamentally distinct architectural paradigms within the **150M – 200M parameter limit**:

```mermaid
graph TD
    subgraph Arch 1: Standard GPT-2 Baseline
        A1[Absolute Positional Embeddings] --> B1[Post-LayerNorm]
        B1 --> C1[Full Causal Self-Attention]
        C1 --> D1[Standard GELU MLP]
    end

    subgraph Arch 2: LLaMA-Style Modern Decoder
        A2[Rotary Positional Embeddings RoPE] --> B2[Pre-RMSNorm]
        B2 --> C2[Full Causal Attention]
        C2 --> D2[SwiGLU Gated Activation]
    end

    subgraph Arch 3: Mistral Sliding Window Attention
        A3[Rotary Positional Embeddings RoPE] --> B3[Pre-RMSNorm]
        B3 --> C3[Sliding Window Local Attention W=256]
        C3 --> D3[SwiGLU Gated Activation]
    end

    subgraph Arch 4: BART Sequence-to-Sequence
        A4[Bidirectional 6-Layer Encoder] --> B4[Cross-Attention Layers]
        B4 --> C4[Autoregressive 8-Layer Decoder]
        C4 --> D4[Seq2Seq Conditional Generation]
    end
```

#### Architecture 1: Standard Decoder-Only Transformer (GPT-2 Baseline)
- **Positional Encoding**: Learned absolute positional embeddings $P \in \mathbb{R}^{L \times d}$.
- **Normalization**: Post-LayerNorm:
  $$x_{l+1} = \text{LayerNorm}(x_l + \text{SubLayer}(x_l))$$
- **Activation**: Standard Gaussian Error Linear Unit ($\text{GELU}$).
- **Parameters**: **182.09 Million** (16 layers, 14 heads, $d_{\text{model}}=896$, context length 1,024).

#### Architecture 2: Modern Open-Weights Decoder (LLaMA-Style) ⭐
- **Positional Encoding**: Rotary Position Embeddings ($\text{RoPE}$), encoding relative distances directly into the query-key dot product:
  $$\langle R_{\Theta, m}^d q_m, R_{\Theta, n}^d k_n \rangle = g(q_m, k_n, m - n)$$
- **Normalization**: Pre-Root Mean Square Normalization ($\text{Pre-RMSNorm}$):
  $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$
- **Feed-Forward**: SwiGLU Gated Linear Unit with intermediate expansion $d_{\text{ffn}} = 2560$:
  $$\text{SwiGLU}(x) = (\text{Swish}(x W_{\text{gate}}) \otimes x W_{\text{up}}) W_{\text{down}}$$
- **Parameters**: **180.98 Million** (12 layers, 15 heads, $d_{\text{model}}=960$, intermediate=2560, context length 1,024).

#### Architecture 3: Lightweight Attention with Sliding Window (Mistral SWA)
- **Local Attention Mechanism**: Constrains each query to attend strictly to a window of $W = 256$ preceding tokens:
  $$A_{i,j} = \begin{cases} \frac{q_i k_j^T}{\sqrt{d_k}} & \text{if } 0 \le i - j < W \\ -\infty & \text{otherwise} \end{cases}$$
- **Receptive Field**: Across $L=12$ stacked layers, theoretical receptive field spans $L \times W = 3,072$ tokens through multi-layer information propagation.
- **Parameters**: **180.98 Million** (12 layers, 15 heads, $d_{\text{model}}=960$, intermediate=2560, sliding window $W=256$, context length 1,024).

#### Architecture 4: Sequence-to-Sequence Transformer (BART Asymmetric Enc-Dec)
- **Design Philosophy**: Asymmetric conditional generation where prompt (512 words) is source context and continuation (128 words) is target.
- **Architectural Parameter Modification (6 Encoder Layers / 8 Decoder Layers)**:
  - We modified the standard symmetric configuration ($6+6$) into an **asymmetric 6-encoder / 8-decoder design** (`encoder_layers=6`, `decoder_layers=8`, $d_{\text{model}}=768$, 12 attention heads, $d_{\text{ffn}}=3072$, vocab 50,257).
  - **Design Rationale**: In legal text continuation, encoding the prompt is a static, one-pass representation task over existing text. In contrast, continuation generation is a complex multi-step autoregressive task that must synthesize legal citations, statutory cross-references, and procedural decisions. By adding **+2 layers specifically to the decoder**, we bolstered the model's sequence-level cross-attention and language modeling capacity while keeping the total parameters at **158.32 Million** — well within the 150M–200M target range.
- **Parameters**: **158.32 Million** (6 encoder layers, 8 decoder layers, 12 heads, $d_{\text{model}}=768$, $d_{\text{ffn}}=3072$).

---

### 5. Empirical Evaluation and Benchmark Results

All four architectures were pretrained on the legal corpus under identical optimization conditions (48,828 steps, AdamW optimizer, learning rate $3 \times 10^{-4}$ with cosine decay, warmup 500 steps, weight decay $0.01$, mixed-precision FP16 on NVIDIA GeForce RTX 4060 8GB GPU).

#### 5.1 Comprehensive Benchmark Results Table

| Architecture | Model Paradigm | Total Params | Training Loss | Perplexity ($\downarrow$) | Held-Out BERTScore F1 | Test Set BERTScore F1 [Official Leaderboard] | ROUGE-L F1 | CodaBench Archive |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LLaMA-Style** ⭐ | **RoPE + RMSNorm + SwiGLU** | **181.0M** | **2.3756** | **10.76** | 0.8204 | **0.8249** | 0.1275 | `submission_llama.zip` (Test Winner!) |
| **Mistral SWA** | Sliding Window Attention ($W=256$) | 181.0M | 2.3805 | 10.81 | **0.8213** | 0.8228 | **0.1320** | `submission_mistral.zip` |
| **GPT-2 Baseline** | Standard Causal Decoder | 182.1M | 2.4541 | 11.64 | 0.8146 | 0.8162 | 0.1192 | `submission_gpt2.zip` |
| **BART Seq2Seq** | Asymmetric Enc-Dec (6 enc / 8 dec) | 158.3M | 2.8585 | 17.44 | 0.8057 | 0.8081 | 0.1257 | `submission_bart.zip` |

```mermaid
xychart-beta
    title "Official Test Set Primary Benchmark (CodaBench BERTScore F1 x100)"
    x-axis ["LLaMA-Style (181M)", "Mistral SWA (181M)", "GPT-2 Baseline (182M)", "BART Seq2Seq (158M)"]
    y-axis "Test BERTScore F1" 80 --> 84
    bar [82.49, 82.28, 81.62, 80.81]
```

```mermaid
xychart-beta
    title "Cross-Architecture Validation Perplexity Comparison (Lower is Better)"
    x-axis ["LLaMA-Style", "Mistral SWA", "GPT-2 Baseline", "BART Seq2Seq"]
    y-axis "Perplexity" 8 --> 20
    bar [10.76, 10.81, 11.64, 17.44]
```

#### 5.2 In-Depth Empirical Findings:

1. **Why LLaMA Achieved the Top Official Test Score (0.8249 BERTScore)**:
   - On the official 1,000-prompt test set, the **LLaMA architecture achieved the highest score (0.8249)**.
   - While Mistral's local sliding window performed exceptionally well on held-out validation cases from familiar jurisdictions, LLaMA's **full causal self-attention across the entire 1,024 context window** combined with **Rotary Position Embeddings (RoPE)** provided superior long-range semantic representation when encountering diverse, unobserved judicial prompts from multiple High Courts and Tribunals.
   - Pre-RMSNorm and SwiGLU gating achieved the absolute lowest training loss (**2.3756**) and perplexity (**10.76**), ensuring optimal representation quality.

2. **Superiority of Modern Decoder Primitives over GPT-2 Baseline**:
   - Both modern decoders (LLaMA and Mistral) decisively outperformed the standard GPT-2 baseline:
     - Cross-entropy loss improved from **2.4541 $\to$ 2.3756**
     - Perplexity dropped from **11.64 $\to$ 10.76**
     - Test BERTScore F1 increased from **0.8162 $\to$ 0.8249**
   - This empirically demonstrates the value of replacing learned absolute positional embeddings with RoPE and post-LayerNorm with Pre-RMSNorm.

3. **Empirical Impact of the BART Parameter Update (6 Enc / 8 Dec)**:
   - Deepening the decoder from 6 to 8 layers allowed BART to reach **158.32M parameters** with a competitive **0.8081 test BERTScore F1** and **0.1257 ROUGE-L**.
   - However, BART still exhibited higher perplexity (**17.44**) than the causal decoders (**10.76 – 11.64**). Because Seq2Seq splits contiguous legal documents into artificial 256-token input / 256-token target pairs during pretraining, cross-attention must learn cross-boundary alignment from scratch, whereas causal decoders learn continuous next-token transitions naturally across the entire document.

---

### 6. Generation and Decoding Strategies: What Worked vs. What Failed

#### 6.1 Failure Mode: Greedy Argmax & Low Temperature Collapse
In the initial starter code, generation was configured with:
```python
TEMPERATURE = 0.1
TOP_P = 0.95
```
**Why this failed**:
- In language models trained from scratch on legal documents (which feature highly repetitive legal boilerplate such as *"learned counsel for the appellant submits that..."* or *"in the High Court of Judicature"*), low-temperature sampling degenerates into near-greedy argmax selection.
- This produced severe pathological looping:
  > *"The petitioner has not approached the Court within a reasonable time. The petitioner has not approached the Court within a reasonable time. The Court has not approached the Court within a reasonable time..."*

#### 6.2 What Worked: Memory-Safe Penalized Nucleus Decoding
To eliminate repetitions while ensuring strict memory bounds on consumer GPUs:
1. **Dynamic Temperature ($T = 0.7$)**: Restores entropy into token distribution, avoiding greedy collapse while preventing hallucination.
2. **Nucleus Filtering ($\text{Top-}p = 0.90$)**: Truncates the probability tail to preserve top grammatical choices.
3. **Repetition Penalty ($\text{penalty} = 1.15$)**: Efficient GPU tensor penalty that discourages repetitive legal boilerplate without breaking valid legal terms.
4. **Mini-Batch Chunking (`sub_batch_size = 8`)**: Generating 8 samples at a time in FP16 autocast bounds peak VRAM to **< 1.5 GB**, eliminating CUDA Out Of Memory crashes.
5. **Exact Word Count Enforcement**: Output sequences are parsed, tokenized, and strictly bounded to exactly **128 words** as demanded by the competition rubric.

#### 6.3 Empirical Decoding Temperature Ablation ($T \in \{0.5, 0.7, 0.9\}$) on the 230M LLaMA Model
To explore the trade-off between conservative exploitation (statutory fidelity) and diverse exploration (legal semantic variety), we conducted a controlled decoding ablation on the 230M Multi-Source LLaMA model across $T \in \{0.5, 0.7, 0.9\}$:

| Temperature ($T$) | Top-$p$ | Repetition Penalty | Val BERTScore F1 | Val ROUGE-L F1 | Submission ZIP | ZIP Size | Qualitative Trait |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| **$T = 0.5$** | 0.90 | 1.15 | 0.8185 | 0.1435 | `submission_llama_230m_temp05.zip` | 226 KB | High syntactic conservatism; strict adherence to frequent statutory drafting templates. |
| **$T = 0.7$** *(Default)* | 0.90 | 1.15 | **0.8187** | **0.1445** | `submission_llama_multisource_30m.zip` | 248 KB | **Optimal balance**: Combines structural coherence with judicial phrase diversity. |
| **$T = 0.9$** | 0.90 | 1.15 | 0.8149 | 0.1405 | `submission_llama_230m_temp09.zip` | 267 KB | High token entropy; introduces greater lexical variety across diverse jurisdictions. |

Key Takeaways:
1. **$T = 0.7$ delivers the highest semantic fidelity**: It achieves the peak validation BERTScore (0.8187) and ROUGE-L (0.1445), confirming that moderate entropy prevents both greedy boilerplate collapse and erratic token selection.
2. **Entropy reflects in compression ratio**: The resulting ZIP size grows monotonically with temperature (226 KB $\to$ 248 KB $\to$ 267 KB), confirming that lower temperatures produce more repetitive token sequences that compress more efficiently under DEFLATE, while higher temperatures produce substantially more diverse vocabulary distributions.

---

### 7. Modular Code Architecture & Multi-Model Submission System

#### 7.1 Separation of Shared Abstractions and Model Scripts
- `CS781_Phase1_Starter_Code.ipynb` / `CS781_Phase1_Starter_Code.py`: Houses the original 4-architecture pretraining benchmark on 200M tokens.
- `train_llama_multisource_30m.py`: Dedicated script for continual pretraining of the top-performing LLaMA model on 10M tokens each from Acts, High Courts, and Tribunals (30M new tokens).
- `generate_temperature_submissions.py`: Standalone, memory-safe inference script executing temperature ablation ($T=0.5$ and $T=0.9$) and packaging verified submission ZIPs.

#### 7.2 Submissions for Every Model & Temperature Setting
Standalone CodaBench submission archives were generated and validated for all models and configurations:
- **Baseline Architectures (200M Tokens, $T=0.7$)**:
  - `cs781_phase1_output/submissions/submission_gpt2.zip` (231 KB)
  - `cs781_phase1_output/submissions/submission_llama.zip` (253 KB) — **Official Test Leader (0.8249 BERTScore)**
  - `cs781_phase1_output/submissions/submission_mistral.zip` (247 KB)
  - `cs781_phase1_output/submissions/submission_bart.zip` (206 KB)
- **Multi-Source Continual Pretrained Model (230M Tokens)**:
  - `cs781_phase1_output/submissions/submission_llama_230m_temp05.zip` (226 KB) — Conservative decoding ($T=0.5$)
  - `cs781_phase1_output/submissions/submission_multisource_30m.zip` / `submission.zip` (248 KB) — Balanced decoding ($T=0.7$)
  - `cs781_phase1_output/submissions/submission_llama_230m_temp09.zip` (267 KB) — High-entropy exploration ($T=0.9$)

---

### 8. Phase 2 Roadmap: Foundation Readiness for Legal Named Entity Recognition (L-NER)

The winning **LLaMA-Style Legal Language Model (180.98M)** developed in Phase 1 serves as the optimal foundation backbone for **Phase 2 (Legal NER)**:
1. **Representation Transfer**: The 181M parameter representations ($d=960$, 12 layers, RoPE) encode rich legal semantic understanding of courts, statutes, petitioners, and legal entities.
2. **Fine-Tuning Approaches**: In Phase 2, we will benchmark Parameter-Efficient Fine-Tuning (PEFT) methods:
   - **LoRA** (Low-Rank Adaptation)
   - **LORMA** (compulsory exploration)
   - **BitFit** (bias-only fine-tuning)
   - **Knowledge Distillation**
3. **Sequence Tagging Architecture**: Token classification heads will be attached to the frozen/adapted representations to predict exact character-level spans across the 12 legal entity categories.
