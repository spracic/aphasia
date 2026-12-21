import json
import csv
import time
from typing import List, Dict, Optional, Tuple
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

torch.set_grad_enabled(False)

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    llm_int8_enable_fp32_cpu_offload=True
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype=torch.float16,
    quantization_config=bnb_config,
    #low_cpu_mem_usage=True,
)

model.eval()
model.config.use_cache = True

SYSTEM_PROMPT = """
You are a clinical linguistic reconstruction system specialised in Spanish dyslexia.

Correct spelling, grammar, punctuation and word forms while preserving meaning.

Return ONLY valid JSON:
{
  "original":"",
  "corrected":"",
  "changes_made":[]
}
"""

def generate_fast(prompt, max_new_tokens=150):
    messages = [{"role": "user", "content": prompt}]

    model_inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    model_inputs = {k: v.to(model.device) for k, v in model_inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    input_length = model_inputs["input_ids"].shape[1]
    gen = out[0][input_length:]

    return tokenizer.decode(gen, skip_special_tokens=True).strip()

def load_few_shot_examples(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def build_few_shot_block(d):
    s = ""
    for ex in d:
        s += json.dumps(ex, ensure_ascii=False) + "\n\n"
    return s

def load_parallel_corpus(path):
    rows = []
    with open(path, encoding="latin-1") as f:
        r = csv.DictReader(f)
        for n, row in enumerate(r, 2):
            dys = row.get("text_dislexico", "").strip()
            clean = row.get("text_limpio", "").strip()
            if dys:
                rows.append((dys, clean, n))
    return rows

def build_prompt(fs, text):
    return f"{SYSTEM_PROMPT}\n\nFEW SHOT EXAMPLES:\n{fs}\n\nReconstruct:\n{text}"

def safe_json_parse(text):
    """
    Finds the outer-most JSON object in the model's text response.
    This is immune to braces occurring inside JSON string values.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        obj = json.loads(text[start:end+1])
        if {"original", "corrected", "changes_made"}.issubset(obj):
            return obj
    except json.JSONDecodeError:
        pass
    return None

class DyslexiaCorrector:
    def __init__(self, fewshot):
        ex = load_few_shot_examples(fewshot)
        self.few_shot_block = build_few_shot_block(ex)
        self.stats = {"total_sentences": 0, "successful": 0, "failed": 0, "total_time": 0}

    def process_sentence(self, text, row):
        self.stats["total_sentences"] += 1
        prompt = build_prompt(self.few_shot_block, text)
        t = time.time()
        resp = generate_fast(prompt)
        self.stats["total_time"] += time.time() - t
        parsed = safe_json_parse(resp)
        if parsed:
            self.stats["successful"] += 1
        else:
            self.stats["failed"] += 1
        return parsed

    def process_file(self, input_path, output_path):
        entries = load_parallel_corpus(input_path)
        results = []

        with tqdm(entries, desc="Processing sentences") as pbar:
            for dys, clean, row in pbar:
                r = self.process_sentence(dys, row)
                results.append({
                    "row_number": row,
                    "input_dislexico": dys,
                    "target_limpio": clean,
                    "model_original_extracted": r.get("original") if r else None,
                    "model_reconstructed": r.get("corrected") if r else None,
                    "changes_made": r.get("changes_made") if r else None,
                    "parsing_status": "SUCCESS" if r else "FAILED"
                })
                success_rate = (self.stats["successful"] / self.stats["total_sentences"]) * 100
                pbar.set_postfix({
                    "Success %": f"{success_rate:.1f}%",
                    "Failed": self.stats["failed"]
                })

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"statistics": self.stats, "reconstructions": results}, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    corrector = DyslexiaCorrector("few_shot_examples_spanish.json")
    corrector.process_file("dyslexia_parallel_corpus.csv", "reconstructed_output.json")
