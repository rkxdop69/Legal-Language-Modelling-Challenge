import os, sys, json, time, math, random, re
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
    "CASENO": 0.32,
    "PREC": 0.35,
    "APP": 0.25,
    "RESP": 0.25,
    "A.COUNSEL": 0.25,
    "R.COUNSEL": 0.25,
    "JUDGE": 0.25,
    "WIT": 0.22
}

LEGAL_STOPWORDS = {
    'appellant', 'appellants', 'respondent', 'respondents', 'petitioner', 'petitioners',
    'accused', 'plaintiff', 'plaintiffs', 'defendant', 'defendants', 'learned', 'counsel',
    'advocate', 'advocates', 'court', 'state', 'union', 'india', 'bench', 'high court',
    'supreme court', 'order', 'appeal', 'appeals', 'judgment', 'judgments', 'section', 'act',
    'rule', 'rules', 'article', 'articles', 'notice', 'case', 'cases', 'police', 'prosecution',
    'trial', 'tribunal', 'registry', 'authorities', 'authority', 'government', 'dept',
    'department', 'versus', 'para', 'paragraph', 'dated', 'civil', 'criminal', 'writ',
    'hon', 'ble', 'honble', 'justice', 'justices', 'mr', 'mrs', 'ms', 'dr', 'shri', 'smt',
    'ors', 'anr', 'others', 'another', 'etc', 'the', 'and', 'with', 'for', 'from', 'this',
    'that', 'these', 'those', 'they', 'them', 'their', 'there', 'here', 'both', 'all'
}

COMMON_NON_NAMES = {
    'the', 'he', 'she', 'it', 'they', 'both', 'one', 'there', 'this', 'that', 'in', 'as',
    'on', 'at', 'for', 'by', 'to', 'from', 'we', 'you', 'his', 'her', 'their', 'such',
    'no', 'not', 'an', 'a', 'each', 'any', 'some', 'several', 'other', 'another', 'same',
    'evidence', 'witness', 'deposition', 'statement', 'cross', 'chief', 'examination'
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

class CombinedLNERDataset(Dataset):
    def __init__(self, ds1: LNERChunkDataset, ds2: LNERChunkDataset):
        self.samples = ds1.samples + ds2.samples
        self.doc_texts = {**ds1.doc_texts, **ds2.doc_texts}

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

def extract_preamble_parties(text: str) -> Dict[str, str]:
    """
    Extracts Appellant and Respondent names from the preamble before/after VERSUS.
    Returns mapping: entity_text -> label ('APP' or 'RESP').
    """
    party_dict = {}
    preamble = text[:1500]
    m_vs = re.search(r'\b(?:VERSUS|Versus|versus|V/S|vs\.?|v\.?)\b', preamble)
    if not m_vs:
        return party_dict

    before_text = preamble[:m_vs.start()]
    after_text = preamble[m_vs.end():]

    # Clean party helper
    def clean_name(chunk: str) -> Optional[str]:
        # Strip trailing parentheticals or roles
        chunk = re.sub(r'[\(\[\{].*?[\)\]\}]', ' ', chunk)
        chunk = re.sub(r'\b(?:Appellants?|Petitioners?|Respondents?|Defendants?|Another|Others|Ors|Anr)\b', ' ', chunk, flags=re.IGNORECASE)
        chunk = re.sub(r'\b(?:Through|its|Manager|Secretary|General|Dead|L\.?R\.?s?|O\.?S\.?)\b', ' ', chunk, flags=re.IGNORECASE)
        chunk = re.sub(r'[^\w\s\.\&\-]', ' ', chunk)
        chunk = ' '.join(chunk.split()).strip()
        if len(chunk) >= 4 and chunk.lower() not in LEGAL_STOPWORDS:
            return chunk
        return None

    # Find candidate before versus: take last 200 chars before VS
    lines_before = [l.strip() for l in before_text.split('\n') if l.strip()]
    if lines_before:
        # candidate is usually the last 1 or 2 lines
        for cand in lines_before[-2:]:
            c_name = clean_name(cand)
            if c_name and len(c_name.split()) <= 6:
                party_dict[c_name] = "APP"
                break

    # Find candidate after versus: take first 200 chars after VS
    lines_after = [l.strip() for l in after_text.split('\n') if l.strip()]
    if lines_after:
        for cand in lines_after[:2]:
            c_name = clean_name(cand)
            if c_name and len(c_name.split()) <= 6:
                party_dict[c_name] = "RESP"
                break

    return party_dict

def extract_witness_names(text: str) -> List[str]:
    """
    Extracts witness names from Indian judicial markers (PW-X, LW-X, DW-X, CW-X).
    """
    wit_names = set()
    wit_pat = re.compile(r'(?:(?:P\.?W\.?|D\.?W\.?|L\.?W\.?|C\.?W\.?)[ -]*\d+[- :]+([A-Z][a-zA-Z\.\'\- ]+)|([A-Z][a-zA-Z\.\'\- ]+)[ -]*\((?:P\.?W\.?|D\.?W\.?|L\.?W\.?|C\.?W\.?)[ -]*\d+\)|(?:P\.?W\.?|D\.?W\.?|L\.?W\.?|C\.?W\.?)[ -]*\d+[\s,]+([A-Z][a-zA-Z\.\'\- ]+)|([A-Z][a-zA-Z\.\'\- ]+)[,\s]+(?:P\.?W\.?|D\.?W\.?|L\.?W\.?|C\.?W\.?)[ -]*\d+)')
    for m in wit_pat.finditer(text):
        for g in m.groups():
            if g:
                name = g.strip()
                name = re.split(r'[,;:\(\)\[\]\n]|\b(?:was|is|has|had|and|the|deposed|stated|examined|conducted|who|resident)\b', name)[0].strip()
                words = name.split()
                if 1 <= len(words) <= 4:
                    first_word = words[0].lower()
                    if first_word not in COMMON_NON_NAMES and len(name) >= 3 and not any(w in name.lower() for w in ['appellant', 'respondent', 'accused', 'court', 'state']):
                        wit_names.add(name)
    return list(wit_names)

def decode_chunk_predictions(pred_tags, probs, offsets, valid_len, doc_text) -> List[Dict]:
    spans = []
    cur_label = None
    cur_start = None
    cur_end = None
    cur_conf = []

    def flush():
        nonlocal cur_label, cur_start, cur_end, cur_conf
        if cur_label is not None and cur_start is not None and cur_end is not None and cur_start < cur_end:
            mean_c = float(np.mean(cur_conf)) if cur_conf else 0.0
            threshold = CLASS_CONF_THRESHOLDS.get(cur_label, 0.25)
            if mean_c >= threshold:
                s_snap, e_snap = snap_and_clean_span(cur_start, cur_end, doc_text)
                if s_snap is not None and (e_snap - s_snap) >= 2:
                    spans.append({
                        "start": s_snap,
                        "end": e_snap,
                        "label": cur_label,
                        "confidence": mean_c
                    })
        cur_label = None
        cur_start = None
        cur_end = None
        cur_conf = []

    for idx in range(valid_len):
        tag_id = pred_tags[idx]
        tag_str = ID2TAG.get(tag_id, "O")
        s_char, e_char = offsets[idx]

        if s_char == e_char:
            continue

        if tag_str.startswith("B-"):
            flush()
            cur_label = tag_str[2:]
            cur_start = s_char
            cur_end = e_char
            cur_conf = [probs[idx, tag_id]]
        elif tag_str.startswith("I-"):
            lbl = tag_str[2:]
            if cur_label == lbl:
                cur_end = e_char
                cur_conf.append(probs[idx, tag_id])
            else:
                flush()
                cur_label = lbl
                cur_start = s_char
                cur_end = e_char
                cur_conf = [probs[idx, tag_id]]
        else:
            flush()

    flush()
    return spans

def aggregate_and_refine_doc_spans(chunk_spans: List[Dict], doc_text: str) -> List[List[Any]]:
    # CRITICAL: Non-maximum suppression sorted by CONFIDENCE descending!
    # Highest confidence spans win territory first.
    sorted_spans = sorted(chunk_spans, key=lambda x: -x["confidence"])
    final_spans = []

    for span in sorted_spans:
        s, e, l = span["start"], span["end"], span["label"]
        if s >= e or l not in LEGAL_LABELS:
            continue
        overlap = False
        for ex in final_spans:
            ex_s, ex_e = ex[0], ex[1]
            if max(s, ex_s) < min(e, ex_e):
                overlap = True
                break
        if not overlap:
            final_spans.append([int(s), int(e), str(l)])

    # Snap & Clean
    cleaned = []
    for s, e, l in final_spans:
        s_clean, e_clean = snap_and_clean_span(s, e, doc_text)
        if s_clean is not None:
            cleaned.append([s_clean, e_clean, l])

    # Merge Adjacent Connectors
    merged = merge_adjacent_spans(cleaned, doc_text)

    # Apply Preamble Party Grounding
    parties = extract_preamble_parties(doc_text)
    if parties:
        for ent in merged:
            ent_txt = doc_text[ent[0]:ent[1]].strip()
            for p_name, p_label in parties.items():
                if (ent_txt.lower() in p_name.lower() or p_name.lower() in ent_txt.lower()) and len(ent_txt) >= 4:
                    if ent[2] in ["APP", "RESP", "AUTH"]:
                        ent[2] = p_label

    # Apply Witness Extraction & Grounding
    witnesses = extract_witness_names(doc_text)
    if witnesses:
        existing_ranges = set((e[0], e[1]) for e in merged)
        for w_name in witnesses:
            start_pos = 0
            while True:
                idx = doc_text.find(w_name, start_pos)
                if idx == -1:
                    break
                end_idx = idx + len(w_name)
                # Word boundary check
                wb_s = (idx == 0 or not doc_text[idx-1].isalnum())
                wb_e = (end_idx >= len(doc_text) or not doc_text[end_idx].isalnum())
                if wb_s and wb_e:
                    # Check overlap with existing spans
                    overlapping_ent = None
                    for ent in merged:
                        if max(idx, ent[0]) < min(end_idx, ent[1]):
                            overlapping_ent = ent
                            break
                    if overlapping_ent is not None:
                        # Re-label to WIT if it was APP, RESP, or JUDGE
                        if overlapping_ent[2] in ["APP", "RESP", "JUDGE"]:
                            overlapping_ent[2] = "WIT"
                    else:
                        merged.append([idx, end_idx, "WIT"])
                start_pos = idx + 1

    merged.sort(key=lambda x: x[0])
    return merged

def predict_dataset_refined(model: nn.Module, dataset: Any, all_doc_ids: Optional[List[str]] = None, batch_size=8) -> Dict[str, List[List[Any]]]:
    model.eval()
    doc_chunk_spans = defaultdict(list)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs["logits"]
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            pred_ids = torch.argmax(logits, dim=-1).cpu().numpy()

            doc_ids = batch["doc_id"]
            valid_lens = batch["valid_len"].numpy()
            offsets_batch = batch["offsets"].cpu().numpy()

            for i in range(len(doc_ids)):
                did = doc_ids[i]
                v_len = int(valid_lens[i])
                c_offsets = [(int(s), int(e)) for s, e in offsets_batch[i]]
                doc_text = dataset.doc_texts[did]
                spans = decode_chunk_predictions(pred_ids[i], probs[i], c_offsets, v_len, doc_text)
                doc_chunk_spans[did].extend(spans)

    predictions = {}
    all_dids = set(all_doc_ids) if all_doc_ids is not None else set(dataset.doc_texts.keys())
    for did in all_dids:
        raw_spans = doc_chunk_spans.get(did, [])
        doc_text = dataset.doc_texts[did]
        predictions[did] = aggregate_and_refine_doc_spans(raw_spans, doc_text)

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
    print("Testing Enhanced Pipeline on Fold 2 Validation")
    print(f"Active Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("================================================================================")

    base_hf = r'C:\Users\kumar\.cache\huggingface\hub\datasets--Exploration-Lab--CS-781-Capstone\snapshots\89edba6a44d6bb9593fd13b6895b5cd3b06eb82e\Phase_2_LNER\Train'
    f1_text = os.path.join(base_hf, 'fold1-text.json')
    f1_gold = os.path.join(base_hf, 'fold1-gold.json')
    f2_text = os.path.join(base_hf, 'fold2-text.json')
    f2_gold = os.path.join(base_hf, 'fold2-gold.json')

    tokenizer = AutoTokenizer.from_pretrained(BASE_LLAMA_CHECKPOINT)
    tokenizer.pad_token = tokenizer.eos_token

    train_f1_ds = LNERChunkDataset(f1_text, f1_gold, tokenizer, chunk_size=512, stride=128)
    val_f2_ds = LNERChunkDataset(f2_text, f2_gold, tokenizer, chunk_size=512, stride=128)

    with open(f2_gold, "r", encoding="utf-8") as f:
        val_gold = json.load(f)
    val_doc_ids = list(val_gold.keys())

    train_loader = DataLoader(train_f1_ds, batch_size=8, shuffle=True)

    print("\nTraining Model (Top 4 Layers + Classifier) on Fold 1...")
    raw_llama = LlamaForCausalLM.from_pretrained(BASE_LLAMA_CHECKPOINT).model
    model = LLaMAForLNER(raw_llama, num_classes=NUM_TAGS).to(device)

    for layer in model.llama.layers[:-4]:
        for p in layer.parameters():
            p.requires_grad = False

    epochs = 8
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-5, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)

    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        loss_sum = 0
        for batch in train_loader:
            optimizer.zero_grad()
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            out = model(ids, attention_mask=mask, labels=labels)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()
        print(f"    Epoch {epoch+1}/{epochs} - Loss: {loss_sum/len(train_loader):.4f} ({time.time()-t0:.1f}s)")

    print("\nEvaluating on Held-Out Val Fold 2...")
    val_preds = predict_dataset_refined(model, val_f2_ds, all_doc_ids=val_doc_ids, batch_size=8)
    metrics = evaluate_predictions_local(val_gold, val_preds)
    print("=" * 60)
    print(f"PREVIOUS VAL STRICT MACRO-F1: 0.267800")
    print(f"ENHANCED VAL STRICT MACRO-F1: {metrics['macro_f1']:.6f}")
    print(f"ENHANCED VAL MACRO-PRECISION: {metrics['macro_precision']:.6f}")
    print(f"ENHANCED VAL MACRO-RECALL:    {metrics['macro_recall']:.6f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
