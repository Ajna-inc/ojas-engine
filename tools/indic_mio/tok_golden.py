"""Prompt ids of the model's own tokenizer and chat template: tok_golden.py OUT.json."""
import sys, json
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ref_gen
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(ref_gen.M)
texts = ["नमस्ते, आप कैसे हैं?", "The quick brown fox, 1999!", "प्लान तो बढ़िया है, but wait... Have you checked the hotel bookings? Last minute पे रूम मिलना is next to impossible.",
         "मुझे यह फिल्म बहुत पसंद आई! <happy>", "No! I could *never* do it!", "இந்த கோயில்லயா உங்க கல்யாணம் நடந்துச்சு. <surprise>", "જ્યારે પણ મને તેની સખત જરૂર હોય", "क़िला ज़रूर 12345 ।", "আমি ভাত খাই।", "Yes.\nOk"]
json.dump([{"text": t, "ids": ref_gen.prompt_ids(tok, t)[0].tolist()} for t in texts], open(sys.argv[1], "w"), ensure_ascii=False)
