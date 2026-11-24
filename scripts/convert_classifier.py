"""Convert an encoder with a classification head (a cross-encoder reranker or a text classifier:
safetensors, with config.json and tokenizer.json beside it) to the GGUF layout the text-encoder
loader reads, tokenizer and label names included.

usage: convert_classifier.py <checkpoint-dir> <out.gguf> <name>
"""
# HF BERT / RoBERTa / XLM-RoBERTa sequence-classification checkpoint -> GGUF.
# Tensor copying only: no model is run.
import sys, json, os, base64, numpy as np, gguf
from safetensors.numpy import load_file
src, dst, name = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.load(open(os.path.join(src, "config.json")))
assert cfg.get("position_embedding_type", "absolute") == "absolute", "only learned absolute positions are converted"
assert cfg.get("hidden_act", "gelu") == "gelu", "only the gelu activation is converted"
sd = load_file(os.path.join(src, "model.safetensors"))
# The encoder sits under a prefix named for its family; the head does not.
for prefix in ("roberta.", "bert."):
    sd = {k.removeprefix(prefix): v for k, v in sd.items()}
tok = json.load(open(os.path.join(src, "tokenizer.json")))
assert tok["model"]["type"] == "Unigram", "only a unigram vocabulary is converted"
tokens = [p for p, _ in tok["model"]["vocab"]]; scores = [float(s) for _, s in tok["model"]["vocab"]]
types = [1] * len(tokens)
special = {a["content"]: a["id"] for a in tok["added_tokens"]}
for i in special.values(): types[i] = 3
unk = tok["model"]["unk_id"]; types[unk] = 2

def steps(n, key):
    if n is None: return []
    return [m for s in n[key] for m in steps(s, key)] if n["type"] == "Sequence" else [n]
norms = steps(tok.get("normalizer"), "normalizers")
charsmap = next((base64.b64decode(n["precompiled_charsmap"]) for n in norms if n["type"] == "Precompiled"), b"")
# Runs of spaces collapse when a rule replaces them or the text is split on whitespace first.
squeeze = any(n["type"] == "Replace" and " " in json.dumps(n["pattern"]) for n in norms) \
    or any(p["type"] == "WhitespaceSplit" for p in steps(tok.get("pre_tokenizer"), "pretokenizers"))
# The tokens that open and close a text.
post = tok["post_processor"]
if post["type"] == "TemplateProcessing":
    ends = [special[p["SpecialToken"]["id"]] for p in post["single"] if "SpecialToken" in p]
    bos, eos = ends[0], ends[-1]
else:
    bos, eos = post["cls"][1], post["sep"][1]

# RoBERTa-style position tables start after the padding index; the rows before are never used.
skip = cfg["pad_token_id"] + 1 if "roberta" in cfg["model_type"] else 0
positions = sd["embeddings.position_embeddings.weight"][skip:]
labels = [cfg["id2label"][str(i)] for i in range(len(cfg["id2label"]))]

w = gguf.GGUFWriter(dst, "bert")
w.add_name(name)
for k, v in [("block_count", cfg["num_hidden_layers"]), ("context_length", len(positions)), ("embedding_length", cfg["hidden_size"]),
             ("feed_forward_length", cfg["intermediate_size"]), ("attention.head_count", cfg["num_attention_heads"]),
             ("pooling_type", 4)]:
    w.add_uint32(f"bert.{k}", v)
w.add_float32("bert.attention.layer_norm_epsilon", cfg["layer_norm_eps"])
w.add_bool("bert.attention.causal", False)
w.add_array("bert.classifier.output_labels", labels)
w.add_tokenizer_model("t5"); w.add_tokenizer_pre("default")
w.add_token_list(tokens); w.add_token_scores(scores); w.add_token_types(types)
w.add_bool("tokenizer.ggml.add_space_prefix", True)
w.add_bool("tokenizer.ggml.remove_extra_whitespaces", squeeze)
if charsmap: w.add_array("tokenizer.ggml.precompiled_charsmap", list(charsmap))
for k, v in [("bos_token_id", bos), ("cls_token_id", bos), ("eos_token_id", eos), ("seperator_token_id", eos),
             ("unknown_token_id", unk), ("padding_token_id", cfg["pad_token_id"])]:
    w.add_uint32(f"tokenizer.ggml.{k}", v)
w.add_bool("tokenizer.ggml.add_bos_token", True); w.add_bool("tokenizer.ggml.add_eos_token", True)

def add(name, a, half=False): w.add_tensor(name, np.ascontiguousarray(a, dtype=np.float16 if half else np.float32))
def linear(name, hf, half=True):
    add(f"{name}.weight", sd[hf + ".weight"], half); add(f"{name}.bias", sd[hf + ".bias"])
def norm(name, hf):
    add(f"{name}.weight", sd[hf + ".weight"]); add(f"{name}.bias", sd[hf + ".bias"])
add("token_embd.weight", sd["embeddings.word_embeddings.weight"], True)
add("position_embd.weight", positions)
add("token_types.weight", sd["embeddings.token_type_embeddings.weight"])
norm("token_embd_norm", "embeddings.LayerNorm")
for i in range(cfg["num_hidden_layers"]):
    p = f"encoder.layer.{i}."
    linear(f"blk.{i}.attn_q", p + "attention.self.query"); linear(f"blk.{i}.attn_k", p + "attention.self.key")
    linear(f"blk.{i}.attn_v", p + "attention.self.value"); linear(f"blk.{i}.attn_output", p + "attention.output.dense")
    norm(f"blk.{i}.attn_output_norm", p + "attention.output.LayerNorm")
    linear(f"blk.{i}.ffn_up", p + "intermediate.dense"); linear(f"blk.{i}.ffn_down", p + "output.dense")
    norm(f"blk.{i}.layer_output_norm", p + "output.LayerNorm")
# The head: a hidden map with a tanh, then one output per label. RoBERTa keeps both under
# `classifier`; BERT's hidden map is its pooler.
hidden, out = ("classifier.dense", "classifier.out_proj") if "classifier.out_proj.weight" in sd else ("pooler.dense", "classifier")
linear("cls", hidden, False); linear("cls.output", out, False)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", dst, f"({len(labels)} labels, {len(positions)} positions)")
