import os, sys, json, time, math, random
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, LlamaForCausalLM, LlamaModel, AdamW, get_cosine_schedule_with_warmup

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_LLAMA_CHECKPOINT = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"

LEGAL_LABELS = [
    "APP", "RESP", "A.COUNSEL", "R.COUNSEL",
    "JUDGE", "WIT", "AUTH", "COURT",
    "STAT", "PREC", "DATE", "CASENO"
]

TAG2ID = {"O": 0}
ID2TAG = {0: "O"}
for lbl in LEGAL_LABELS:
    b_tag = f"B-{lbl}"
    i_tag = f"I-{lbl}"
    b_id = len(TAG2ID)
    TAG2ID[b_tag] = b_id
    ID2TAG[b_id] = b_tag
    i_id = len(TAG2ID)
    TAG2ID[i_tag] = i_id
    ID2TAG[i_id] = i_tag

NUM_TAGS = len(TAG2ID)

CLASS_CONF_THRESHOLDS = {
    "DATE": 0.28,
    "COURT": 0.28,
    "STAT": 0.28,
    "AUTH": 0.28,
    "CASENO": 0.30,
    "PREC": 0.32,
    "APP": 0.24,
    "RESP": 0.24,
    "A.COUNSEL": 0.24,
    "R.COUNSEL": 0.24,
    "JUDGE": 0.24,
    "WIT": 0.20
}

LEGAL_STOPWORDS = {
    'appellant', 'appellants', 'respondent', 'respondents', 'petitioner', 'petitioners',
    'accused', 'plaintiff', 'plaintiffs', 'defendant', 'defendants', 'learned', 'counsel',
    'advocate', 'advocates', 'court', 'state', 'union', 'india', 'bench', 'high court',
    'supreme court', 'order', 'appeal', 'appeals', 'judgment', 'judgments', 'section', 'act',
    'rule', 'rules', 'article', 'articles', 'notice', 'case', 'cases', 'police', 'prosecution',
    'trial', 'tribunal', 'registry', 'authorities', 'authority', 'government', 'dept',
    'department', 'versus', 'para', 'paragraph', 'dated', 'civil', 'criminal', 'writ',
    'hon', 'ble', 'honble', 'justice', 'justices', 'mr', 'mrs', 'ms', 'dr', 'shri', 'smt'
}

def create_bidirectional_mask(attention_mask_2d: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    mask_4d = attention_mask_2d[:, None, None, :].to(dtype=dtype)
    mask_4d = (1.0 - mask_4d) * torch.finfo(dtype).min
    return mask_4d

class LNERChunkDataset(Dataset):
    def __init__(self, text_path: str, gold_path: Optional[str] = None, tokenizer=None, chunk_size=512, stride=128):
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.stride = stride
        self.samples = []
        self.doc_encodings = {}

        with open(text_path, "r", encoding="utf-8") as f:
            self.doc_texts = json.load(f)

        gold_dict = {}
        if gold_path and os.path.exists(gold_path):
            with open(gold_path, "r", encoding="utf-8") as f:
                gold_dict = json.load(f)

        for doc_id, text in self.doc_texts.items():
            doc_gold = gold_dict.get(doc_id, [])
            encoding = tokenizer(
                text,
                return_offsets_mapping=True,
                add_special_tokens=False,
                truncation=False
            )
            input_ids = encoding["input_ids"]
            offsets = encoding["offset_mapping"]
            n_tokens = len(input_ids)
            self.doc_encodings[doc_id] = {
                "n_tokens": n_tokens,
                "offsets": offsets
            }

            tag_ids = [TAG2ID["O"]] * n_tokens
            if doc_gold:
                char_to_token = {}
                for tok_idx, (s, e) in enumerate(offsets):
                    for c in range(s, e):
                        char_to_token[c] = tok_idx

                for ent in doc_gold:
                    s_char, e_char, lbl = ent[0], ent[1], ent[2]
                    tok_start = char_to_token.get(s_char)
                    tok_end = char_to_token.get(e_char - 1)
                    if tok_start is not None and tok_end is not None and tok_start <= tok_end:
                        tag_ids[tok_start] = TAG2ID.get(f"B-{lbl}", TAG2ID["O"])
                        for t in range(tok_start + 1, tok_end + 1):
                            tag_ids[t] = TAG2ID.get(f"I-{lbl}", TAG2ID["O"])

            step = chunk_size - stride
            pos = 0
            while pos < n_tokens:
                chunk_ids = input_ids[pos : pos + chunk_size]
                chunk_tags = tag_ids[pos : pos + chunk_size]
                chunk_offsets = offsets[pos : pos + chunk_size]
                cur_len = len(chunk_ids)

                pad_len = chunk_size - cur_len
                padded_ids = chunk_ids + [tokenizer.pad_token_id] * pad_len
                padded_mask = [1] * cur_len + [0] * pad_len
                padded_tags = chunk_tags + [-100] * pad_len
                padded_offsets = chunk_offsets + [(0, 0)] * pad_len

                self.samples.append({
                    "doc_id": doc_id,
                    "pos": pos,
                    "cur_len": cur_len,
                    "input_ids": torch.tensor(padded_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(padded_mask, dtype=torch.long),
                    "labels": torch.tensor(padded_tags, dtype=torch.long),
                    "offsets": torch.tensor(padded_offsets, dtype=torch.long),
                    "valid_len": cur_len
                })

                if pos + chunk_size >= n_tokens:
                    break
                pos += step

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

class LLaMAForLNER(nn.Module):
    def __init__(self, llama_model: LlamaModel, num_classes=25, dropout=0.1):
        super().__init__()
        self.llama = llama_model
        hidden_dim = llama_model.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids, attention_mask=None, labels=None):
        dtype = next(self.llama.parameters()).dtype
        mask_4d = create_bidirectional_mask(attention_mask, dtype) if attention_mask is not None else None
        outputs = self.llama(input_ids=input_ids, attention_mask=mask_4d)
        sequence_output = outputs.last_hidden_state
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100)
        return {"loss": loss, "logits": logits}

def snap_and_clean_span(s: int, e: int, text: str) -> Tuple[Optional[int], Optional[int]]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    if s >= e:
        return None, None

    # Snap start to word boundary if inside word
    while s > 0 and text[s - 1].isalnum() and text[s].isalnum():
        s -= 1

    # Snap end to word boundary if inside word
    while e < len(text) and text[e - 1].isalnum() and text[e].isalnum():
        e += 1

    # Strip trailing/leading punctuation
    punct = ',;:()[]"\''
    while e > s and text[e - 1] in punct:
        e -= 1
    while s < e and text[s] in punct:
        s += 1

    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1

    if s >= e or (e - s) < 2:
        return None, None
    return s, e

def merge_adjacent_spans(spans: List[List[Any]], text: str) -> List[List[Any]]:
    if not spans:
        return []
    spans = sorted(spans, key=lambda x: (x[0], x[1]))
    merged = []
    curr = spans[0]

    for next_span in spans[1:]:
        s1, e1, l1 = curr[0], curr[1], curr[2]
        s2, e2, l2 = next_span[0], next_span[1], next_span[2]

        if l1 == l2 and s2 <= e1 + 6:
            gap = text[e1:s2].strip() if s2 > e1 else ""
            if gap in ['', '-', '/', '&', 'and', 'of', 'the', 'v.', 'vs', 'no.', 'no', 'No.', 'in', 'at']:
                curr = [s1, max(e1, e2), l1]
                continue
        merged.append(curr)
        curr = next_span
    merged.append(curr)
    return merged

def propagate_safe_entities(spans: List[List[Any]], text: str) -> List[List[Any]]:
    confirmed = {}
    for s, e, l in spans:
        if l in ["APP", "RESP", "JUDGE", "A.COUNSEL", "R.COUNSEL"]:
            ent_str = text[s:e].strip()
            if len(ent_str) >= 5 and any(c.isalpha() for c in ent_str):
                if ent_str.lower() not in LEGAL_STOPWORDS:
                    words = ent_str.split()
                    # Only propagate multi-word capitalized names to prevent high-frequency false alarms
                    if len(words) >= 2 and all(w[0].isupper() for w in words if w and w[0].isalpha()):
                        if ent_str not in confirmed:
                            confirmed[ent_str] = l

    if not confirmed:
        return spans

    existing_ranges = set()
    for s, e, _ in spans:
        for p in range(s, e):
            existing_ranges.add(p)

    added = []
    for ent_str, lbl in confirmed.items():
        start_search = 0
        while True:
            idx = text.find(ent_str, start_search)
            if idx == -1:
                break
            end_idx = idx + len(ent_str)
            wb_start = (idx == 0 or not text[idx - 1].isalnum())
            wb_end = (end_idx >= len(text) or not text[end_idx].isalnum())
            if wb_start and wb_end:
                if not any(p in existing_ranges for p in range(idx, end_idx)):
                    added.append([idx, end_idx, lbl])
                    for p in range(idx, end_idx):
                        existing_ranges.add(p)
            start_search = idx + 1

    all_spans = spans + added
    all_spans.sort(key=lambda x: x[0])
    return all_spans

def predict_dataset_token_level(model: nn.Module, dataset: LNERChunkDataset, all_doc_ids: Optional[List[str]] = None, batch_size=4) -> Dict[str, List[List[Any]]]:
    """
    Accumulates token-level logits across overlapping sliding windows.
    Eliminates truncated chunk-edge entities and boundary collisions.
    """
    model.eval()
    
    # Initialize document-level logit accumulators
    doc_logits = {}
    doc_counts = {}
    for doc_id, meta in dataset.doc_encodings.items():
        n_tok = meta["n_tokens"]
        doc_logits[doc_id] = np.zeros((n_tok, NUM_TAGS), dtype=np.float32)
        doc_counts[doc_id] = np.zeros(n_tok, dtype=np.float32)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs["logits"].cpu().numpy()

            doc_ids = batch["doc_id"]
            positions = batch["pos"].numpy()
            cur_lens = batch["cur_len"].numpy()

            for i in range(len(doc_ids)):
                did = doc_ids[i]
                pos = int(positions[i])
                c_len = int(cur_lens[i])
                doc_logits[did][pos : pos + c_len] += logits[i, :c_len]
                doc_counts[did][pos : pos + c_len] += 1.0

    predictions = {}
    target_dids = all_doc_ids if all_doc_ids is not None else list(dataset.doc_texts.keys())

    for did in target_dids:
        text = dataset.doc_texts[did]
        meta = dataset.doc_encodings[did]
        n_tok = meta["n_tokens"]
        offsets = meta["offsets"]
        
        # Average logits
        cnt = np.maximum(doc_counts[did], 1.0)[:, None]
        avg_logits = doc_logits[did] / cnt
        
        # Compute softmax probabilities
        exp_logits = np.exp(avg_logits - np.max(avg_logits, axis=-1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        pred_tags = np.argmax(avg_logits, axis=-1)

        # Document-level BIO decoding
        doc_spans = []
        cur_label = None
        cur_start = None
        cur_end = None
        cur_confs = []

        def flush_ent():
            nonlocal cur_label, cur_start, cur_end, cur_confs
            if cur_label is not None and cur_start is not None and cur_end is not None and cur_start < cur_end:
                mean_c = float(np.mean(cur_confs)) if cur_confs else 0.0
                thresh = CLASS_CONF_THRESHOLDS.get(cur_label, 0.25)
                if mean_c >= thresh:
                    s_clean, e_clean = snap_and_clean_span(cur_start, cur_end, text)
                    if s_clean is not None and (e_clean - s_clean) >= 2:
                        doc_spans.append({
                            "start": s_clean,
                            "end": e_clean,
                            "label": cur_label,
                            "confidence": mean_c
                        })
            cur_label = None
            cur_start = None
            cur_end = None
            cur_confs = []

        for t in range(n_tok):
            tid = pred_tags[t]
            tag_str = ID2TAG.get(tid, "O")
            s_c, e_c = offsets[t]
            if s_c == e_c:
                continue

            if tag_str.startswith("B-"):
                flush_ent()
                cur_label = tag_str[2:]
                cur_start = s_c
                cur_end = e_c
                cur_confs = [probs[t, tid]]
            elif tag_str.startswith("I-"):
                lbl = tag_str[2:]
                if cur_label == lbl:
                    cur_end = e_c
                    cur_confs.append(probs[t, tid])
                else:
                    # Do not start orphan I- tags unless confidence is high (> 0.50)
                    if probs[t, tid] > 0.50:
                        flush_ent()
                        cur_label = lbl
                        cur_start = s_c
                        cur_end = e_c
                        cur_confs = [probs[t, tid]]
                    else:
                        flush_ent()
            else:
                flush_ent()
        flush_ent()

        # Non-maximum suppression by confidence
        sorted_spans = sorted(doc_spans, key=lambda x: -x["confidence"])
        final_spans = []
        for sp in sorted_spans:
            s, e, l = sp["start"], sp["end"], sp["label"]
            overlap = False
            for ex in final_spans:
                if max(s, ex[0]) < min(e, ex[1]):
                    overlap = True
                    break
            if not overlap:
                final_spans.append([s, e, l])

        # Merge adjacent connectors & clean
        final_spans.sort(key=lambda x: x[0])
        merged = merge_adjacent_spans(final_spans, text)
        propagated = propagate_safe_entities(merged, text)
        predictions[did] = propagated

    return predictions

def evaluate_predictions_local(truth_dict: Dict[str, Any], pred_dict: Dict[str, Any]) -> Dict[str, float]:
    stats = {l: [0, 0, 0] for l in LEGAL_LABELS}
    for did, gold_ents in truth_dict.items():
        g_set = set((ent[0], ent[1], ent[2]) for ent in gold_ents)
        p_set = set((ent[0], ent[1], ent[2]) for ent in pred_dict.get(did, []))

        for l in LEGAL_LABELS:
            gs = {x for x in g_set if x[2] == l}
            ps = {x for x in p_set if x[2] == l}
            stats[l][0] += len(gs & ps)       # TP
            stats[l][1] += len(ps - gs)       # FP
            stats[l][2] += len(gs - ps)       # FN

    precisions = []
    recalls = []
    f1s = []
    per_class = {}
    for l in LEGAL_LABELS:
        tp, fp, fn = stats[l]
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
        precisions.append(pr)
        recalls.append(rc)
        f1s.append(f)
        per_class[l] = {"precision": pr, "recall": rc, "f1": f, "tp": tp, "fp": fp, "fn": fn}
        print(f"  {l:10s} | P: {pr:.4f} | R: {rc:.4f} | F1: {f:.4f} (TP: {tp:4d}, FP: {fp:4d}, FN: {fn:4d})")

    macro_f1 = sum(f1s) / len(f1s)
    macro_p = sum(precisions) / len(precisions)
    macro_r = sum(recalls) / len(recalls)

    return {
        "macro_f1": macro_f1,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "per_class": per_class
    }

def main():
    print("================================================================================")
    print("Testing 12-Layer Full Fine-Tuning with Token-Level Logit Accumulation")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("================================================================================")

    base_hf = r'C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\89edba6a44d6bb9593fd13b6895b5cd3b06eb82e\Phase_2_LNER\Train'
    f1_text = os.path.join(base_hf, 'fold1-text.json')
    f1_gold = os.path.join(base_hf, 'fold1-gold.json')
    f2_text = os.path.join(base_hf, 'fold2-text.json')
    f2_gold = os.path.join(base_hf, 'fold2-gold.json')

    tokenizer = AutoTokenizer.from_pretrained(BASE_LLAMA_CHECKPOINT)
    tokenizer.pad_token = tokenizer.eos_token

    print("\nLoading datasets...")
    train_ds = LNERChunkDataset(f1_text, f1_gold, tokenizer, chunk_size=512, stride=128)
    val_ds = LNERChunkDataset(f2_text, f2_gold, tokenizer, chunk_size=512, stride=128)
    print(f"Train chunks: {len(train_ds)}, Val chunks: {len(val_ds)}")

    with open(f2_gold, "r", encoding="utf-8") as f:
        val_gold = json.load(f)
    val_doc_ids = list(val_gold.keys())

    # Build model: UNFREEZE ALL 12 LAYERS
    raw_llama = LlamaForCausalLM.from_pretrained(BASE_LLAMA_CHECKPOINT).model
    model = LLaMAForLNER(raw_llama, num_classes=NUM_TAGS).to(device)

    # All parameters trainable
    for p in model.parameters():
        p.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Trainable Parameters: {trainable_params:,} (100% Backbone Unfrozen)")

    # Discriminative learning rates: backbone 1.5e-5, head 6e-5
    optimizer_grouped_parameters = [
        {"params": [p for n, p in model.llama.named_parameters()], "lr": 1.5e-5, "weight_decay": 0.01},
        {"params": [p for n, p in model.classifier.named_parameters()], "lr": 6e-5, "weight_decay": 0.0}
    ]
    optimizer = AdamW(optimizer_grouped_parameters)

    batch_size = 4
    grad_accum_steps = 2
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    epochs = 8
    total_steps = (len(train_loader) // grad_accum_steps) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)

    print(f"\nTraining for {epochs} epochs (batch_size={batch_size}, accum={grad_accum_steps}, effective_batch=8)...")
    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        loss_sum = 0
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            out = model(ids, attention_mask=mask, labels=labels)
            loss = out["loss"] / grad_accum_steps
            loss.backward()
            loss_sum += loss.item() * grad_accum_steps
            
            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
        
        avg_loss = loss_sum / len(train_loader)
        vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        print(f"  Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - VRAM: {vram:.2f} GB ({time.time()-t0:.1f}s)")

    print("\nEvaluating on Held-Out Val Fold 2 with Token-Level Logit Accumulation...")
    val_preds = predict_dataset_token_level(model, val_ds, all_doc_ids=val_doc_ids, batch_size=4)
    metrics = evaluate_predictions_local(val_gold, val_preds)

    print("=" * 60)
    print(f"NEW VAL STRICT MACRO-F1:        {metrics['macro_f1']:.6f}")
    print(f"NEW VAL STRICT MACRO-PRECISION: {metrics['macro_precision']:.6f}")
    print(f"NEW VAL STRICT MACRO-RECALL:    {metrics['macro_recall']:.6f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
