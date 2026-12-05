from transformers import AutoTokenizer

tokenizer_path = "./cs781_phase1_output/checkpoints/LLaMA-style_RoPE_RMSNorm_SwiGLU_181M_MultiSource_30M"
tok = AutoTokenizer.from_pretrained(tokenizer_path)
print("Tokenizer vocab size:", tok.vocab_size)
print("Len tokenizer:", len(tok))
