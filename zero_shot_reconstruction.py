import json
import torch
from typing import List, Dict, Deque, Optional, Tuple
from collections import deque
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from tqdm import tqdm
import time
import traceback

torch.set_grad_enabled(False)

model_name = "mistralai/Mistral-7B-Instruct-v0.2"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.float16,
    quantization_config=bnb_config,
    low_cpu_mem_usage=True,
)

model.config.use_cache = True
model.eval()

def generate_fast(prompt: str, max_new_tokens: int = 150):
    messages = [{"role": "user", "content": prompt}]

    enc = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    )

    input_ids = enc["input_ids"].to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
            num_beams=1,
            temperature=0.1,  # Slight temperature for consistency
        )

    prompt_length = input_ids.size(1)
    generated_tokens = outputs[0][prompt_length:]

    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

def load_dialogue_files_fast(path: str) -> List[Tuple[str, str, int]]:
    """Load dialogue preserving all lines with speaker information"""
    dialogue_entries = []

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue

        if line.upper().startswith("INV:"):
            text = line.split(":", 1)[1].strip()
            dialogue_entries.append(("INV", text, line_num))
        elif line.upper().startswith("PAR:"):
            text = line.split(":", 1)[1].strip()
            dialogue_entries.append(("PAR", text, line_num))
        else:
            print(f"Warning: Line {line_num} without speaker prefix: {line[:50]}...")

    return dialogue_entries

# ZERO-SHOT SYSTEM PROMPT - More detailed since no examples are provided
SYSTEM_PROMPT = """
You are a clinical linguistic reconstruction system specialised in Spanish Global aphasia.

TASK: Reconstruct aphasic Spanish utterances into grammatically correct Spanish while preserving meaning.

RULES:
1. Fix grammatical errors (missing articles, verb conjugation, word order)
2. Preserve repetitions unless they are clearly pathological
3. Maintain the original meaning and intent
4. Keep the patient's voice and style

OUTPUT FORMAT:
You must respond with ONLY a valid JSON object in this exact format:
{
  "original": "the original utterance",
  "corrected": "the reconstructed utterance",
  "error_types_detected": ["list", "of", "error", "types"],
  "changes_made": ["list", "of", "specific", "changes"]
}

POSSIBLE ERROR TYPES:
- missing_articles
- verb_conjugation
- word_order
- simplification
- neologism
- phonological_paraphasia
- semantic_paraphasia

Do not include any explanations, markdown, or additional text outside the JSON.
"""

def build_zero_shot_prompt(history: str, patient_turn: str, turn_info: str = ""):
    """Build prompt without few-shot examples"""
    context = f"\nCONTEXT: {turn_info}" if turn_info else ""
    return f"""
{SYSTEM_PROMPT}

CONVERSATION HISTORY (last exchanges):
{history}{context}

PATIENT UTTERANCE TO RECONSTRUCT:
"{patient_turn}"

Remember: Return ONLY valid JSON with the required fields.
"""

def safe_json_parse_fast(text: str):
    """Enhanced JSON parsing with detailed error logging"""
    if not text or len(text.strip()) == 0:
        return None, "Empty response"

    if text.startswith("{") and text.endswith("}"):
        try:
            return json.loads(text), None
        except json.JSONDecodeError as e:
            pass

    start = text.find("{")
    if start == -1:
        return None, f"No JSON object found in response: {text[:100]}..."

    count = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            count += 1
        elif text[i] == "}":
            count -= 1
            if count == 0:
                try:
                    json_str = text[start:i+1]
                    return json.loads(json_str), None
                except json.JSONDecodeError as e:
                    return None, f"JSON decode error: {str(e)} in extracted text: {json_str[:100]}..."

    return None, f"Unclosed JSON bracket in response: {text[start:start+100]}..."

class ZeroShotAphasiaCorrector:

    def __init__(self, k: int=6):
        """
        Initialize zero-shot aphasia corrector.

        Args:
            k: Number of recent exchanges to keep in memory (default: 6)
        """
        print("Initializing Zero-Shot Aphasia Corrector...")

        self.k = k

        start_time = time.time()

        # Store history as (speaker, text) tuples
        self.history_buffer: Deque[Tuple[str, str]] = deque(maxlen=k * 2)  # k exchanges * 2 speakers

        # Track consecutive patient sentences
        self.consecutive_patient_count = 0

        # Enhanced statistics
        self.stats = {
            "total_patient_sentences": 0,
            "successful": 0,
            "failed": 0,
            "total_time": 0,
            "multi_sentence_turns": 0,
            "failure_reasons": {
                "empty_response": 0,
                "no_json": 0,
                "malformed_json": 0,
                "missing_required_fields": 0,
                "timeout": 0,
                "other": 0
            },
            "error_type_frequency": {},  # Track which error types are detected
            "token_stats": {
                "min_tokens": float('inf'),
                "max_tokens": 0,
                "total_tokens": 0
            }
        }

        load_time = time.time() - start_time
        print(f"Initialized in {load_time:.2f}s with k={k}")
        print(f"Using ZERO-SHOT prompting (no examples provided)")

    def _format_history(self) -> str:
        """Format history with clear turn structure"""
        if not self.history_buffer:
            return "No recent conversation history."

        formatted = []
        for speaker, text in self.history_buffer:
            formatted.append(f"{speaker}: {text}")

        return "\n".join(formatted)

    def _get_turn_context(self) -> str:
        """Provide context about whether this is a single or multi-sentence turn"""
        if self.consecutive_patient_count == 0:
            return "This is the start of a new patient turn."
        elif self.consecutive_patient_count == 1:
            return "This is the second sentence in a multi-sentence patient turn."
        else:
            return f"This is sentence {self.consecutive_patient_count + 1} in a multi-sentence patient turn."

    def _validate_reconstruction(self, parsed: Dict, original_text: str) -> Tuple[bool, str]:
        """Validate that the reconstruction has all required fields"""
        required_fields = ["original", "corrected", "error_types_detected", "changes_made"]

        for field in required_fields:
            if field not in parsed:
                return False, f"Missing required field: {field}"

        if not isinstance(parsed["error_types_detected"], list):
            return False, "error_types_detected must be a list"

        if not isinstance(parsed["changes_made"], list):
            return False, "changes_made must be a list"

        # Track error type frequencies for statistics
        for error_type in parsed["error_types_detected"]:
            self.stats["error_type_frequency"][error_type] = self.stats["error_type_frequency"].get(error_type, 0) + 1

        return True, "Valid"

    def process_patient_sentence(self, text: str, line_num: int, pbar: tqdm = None) -> Optional[Dict]:
        """
        Process a single patient sentence with zero-shot prompting.
        """
        self.consecutive_patient_count += 1
        self.stats["total_patient_sentences"] += 1

        is_multi_sentence = self.consecutive_patient_count > 1
        if is_multi_sentence and self.consecutive_patient_count == 2:
            self.stats["multi_sentence_turns"] += 1

        turn_context = self._get_turn_context()

        # Build zero-shot prompt
        recent_history = self._format_history()
        prompt = build_zero_shot_prompt(
            recent_history,
            text,
            turn_info=f"Line {line_num}. {turn_context}"
        )

        # Track tokens
        token_count = len(tokenizer.encode(prompt))
        self.stats["token_stats"]["total_tokens"] += token_count
        self.stats["token_stats"]["min_tokens"] = min(self.stats["token_stats"]["min_tokens"], token_count)
        self.stats["token_stats"]["max_tokens"] = max(self.stats["token_stats"]["max_tokens"], token_count)

        # Generate reconstruction with timeout
        start_time = time.time()
        try:
            # Add timeout mechanism
            import signal
            class TimeoutError(Exception):
                pass

            def timeout_handler(signum, frame):
                raise TimeoutError("Generation timed out")

            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(30)  # 30 second timeout

            response = generate_fast(prompt, max_new_tokens=180)  # Slightly longer for zero-shot

            signal.alarm(0)  # Disable alarm

        except TimeoutError:
            elapsed = time.time() - start_time
            self.stats["failed"] += 1
            self.stats["failure_reasons"]["timeout"] += 1
            if pbar:
                pbar.write(f"Line {line_num}: TIMEOUT after {elapsed:.1f}s")
            self.history_buffer.append(("PAR", text))
            return None
        except Exception as e:
            elapsed = time.time() - start_time
            self.stats["failed"] += 1
            self.stats["failure_reasons"]["other"] += 1
            if pbar:
                pbar.write(f"Line {line_num}: ERROR - {str(e)}")
            traceback.print_exc()
            self.history_buffer.append(("PAR", text))
            return None

        elapsed = time.time() - start_time
        self.stats["total_time"] += elapsed

        # Parse with detailed error
        parsed, error_msg = safe_json_parse_fast(response)

        if pbar:
            turn_indicator = "NEW TURN" if not is_multi_sentence else f"🔹 Sentence {self.consecutive_patient_count}"
            pbar.write(f"  {turn_indicator} Line {line_num}: {text[:60]}...")

        # Handle parsing failures
        if parsed is None:
            self.stats["failed"] += 1

            # Categorize failure reason
            if error_msg:
                if "Empty" in error_msg:
                    self.stats["failure_reasons"]["empty_response"] += 1
                elif "No JSON" in error_msg:
                    self.stats["failure_reasons"]["no_json"] += 1
                elif "JSON decode" in error_msg:
                    self.stats["failure_reasons"]["malformed_json"] += 1
                else:
                    self.stats["failure_reasons"]["other"] += 1
            else:
                self.stats["failure_reasons"]["other"] += 1

            if pbar:
                pbar.write(f"Failed ({elapsed:.1f}s)")
                if error_msg:
                    pbar.write(f"        Reason: {error_msg}")
                # Show sample of bad response for debugging
                pbar.write(f"Raw response: {response[:150]}...")

            self.history_buffer.append(("PAR", text))
            return None

        # Validate parsed JSON
        is_valid, validation_error = self._validate_reconstruction(parsed, text)
        if not is_valid:
            self.stats["failed"] += 1
            self.stats["failure_reasons"]["missing_required_fields"] += 1
            if pbar:
                pbar.write(f"Invalid format ({elapsed:.1f}s)")
                pbar.write(f"Reason: {validation_error}")
                pbar.write(f"Parsed: {json.dumps(parsed, ensure_ascii=False)[:150]}...")
            self.history_buffer.append(("PAR", text))
            return None

        self.stats["successful"] += 1
        if pbar:
            pbar.write(f"Reconstructed ({elapsed:.1f}s): {parsed.get('corrected', '')[:60]}...")

        self.history_buffer.append(("PAR", text))

        return parsed

    def process_file(self, input_path: str, output_path: str):
        """Process entire dialogue file with zero-shot prompting."""
        print(f"\nLoading dialogues from {input_path}...")
        dialogue_entries = load_dialogue_files_fast(input_path)

        print(f"Found {len(dialogue_entries)} dialogue lines")
        #print(f"Using rolling window with k={self.k}")
        print("Using ZERO-SHOT prompting")
        print("="*60)

        results = []
        failures_log = []

        with tqdm(total=len(dialogue_entries), desc="Processing", unit="line") as pbar:
            for i, (speaker, text, line_num) in enumerate(dialogue_entries, 1):
                pbar.set_description(f"Line {line_num} [{speaker}]")

                if speaker == "INV":
                    # Therapist speaking - end any ongoing patient turn
                    if self.consecutive_patient_count > 0:
                        self.consecutive_patient_count = 0
                    self.history_buffer.append(("INV", text))

                elif speaker == "PAR":
                    # Patient speaking - process this sentence
                    result = self.process_patient_sentence(text, line_num, pbar)

                    if result:
                        results.append({
                            "line_number": line_num,
                            "speaker": "PAR",
                            "original": result.get("original"),
                            "reconstructed": result.get("corrected"),
                            "error_types": result.get("error_types_detected"),
                            "changes_made": result.get("changes_made"),
                            "turn_position": {
                                "sentence_number": self.consecutive_patient_count,
                                "is_multi_sentence_turn": self.consecutive_patient_count > 1
                            }
                        })
                    else:
                        failures_log.append({
                            "line_number": line_num,
                            "text": text,
                            "context": self._format_history()[-200:]
                        })

                pbar.update(1)

                # Periodic statistics update
                if i % 20 == 0:
                    self._print_interim_stats(pbar)

        print("\nSaving results...")

        # Calculate success rate
        success_rate = (self.stats["successful"] / max(1, self.stats["total_patient_sentences"])) * 100

        top_errors = sorted(self.stats["error_type_frequency"].items(), key=lambda x: x[1], reverse=True)[:10]

        output_data = {
            "model": "zero-shot",
            "configuration": {
                "history_window": self.k,
                "prompt_type": "zero-shot"
            },
            "statistics": {
                "total_patient_sentences": self.stats["total_patient_sentences"],
                "successful_reconstructions": self.stats["successful"],
                "failed_reconstructions": self.stats["failed"],
                "success_rate": f"{success_rate:.1f}%",
                "multi_sentence_turns": self.stats["multi_sentence_turns"],
                "total_processing_time": f"{self.stats['total_time']/60:.1f} minutes",
                "average_time_per_sentence": f"{self.stats['total_time']/max(1, self.stats['total_patient_sentences']):.1f}s",
                "token_statistics": {
                    "min_tokens": self.stats["token_stats"]["min_tokens"] if self.stats["token_stats"]["min_tokens"] != float('inf') else 0,
                    "max_tokens": self.stats["token_stats"]["max_tokens"],
                    "average_tokens": self.stats["token_stats"]["total_tokens"] // max(1, self.stats["total_patient_sentences"])
                },
                "failure_breakdown": self.stats["failure_reasons"],
                "top_error_types_detected": dict(top_errors)
            },
            "reconstructions": results,
            "failures": failures_log
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"\n{'='*60}")
        print(f"ZERO-SHOT PROCESSING COMPLETE!")
        print(f"{'='*60}")
        print(f"\nFINAL STATISTICS:")
        print(f"Total patient sentences: {self.stats['total_patient_sentences']}")
        print(f"Successful: {self.stats['successful']}")
        print(f"Failed: {self.stats['failed']}")
        print(f"Success rate: {success_rate:.1f}%")

        print(f"\nFAILURE BREAKDOWN:")
        for reason, count in self.stats["failure_reasons"].items():
            if count > 0:
                percentage = (count / max(1, self.stats["failed"])) * 100
                print(f"{reason}: {count} ({percentage:.1f}%)")

        print(f"\nTOP ERROR TYPES DETECTED:")
        for error_type, count in top_errors[:5]:
            print(f"{error_type}: {count}")

        print(f"\nTOKEN STATISTICS:")
        print(f"Min tokens: {self.stats['token_stats']['min_tokens'] if self.stats['token_stats']['min_tokens'] != float('inf') else 0}")
        print(f"Max tokens: {self.stats['token_stats']['max_tokens']}")
        print(f"Avg tokens: {self.stats['token_stats']['total_tokens'] // max(1, self.stats['total_patient_sentences'])}")

        print(f"\nTIME STATISTICS:")
        print(f"Total time: {self.stats['total_time']/60:.1f} minutes")
        print(f"Avg time per sentence: {self.stats['total_time']/max(1, self.stats['total_patient_sentences']):.1f}s")

        print(f"\nDetailed results saved to {output_path}")

    def _print_interim_stats(self, pbar):
        """Print interim statistics"""
        success_rate = (self.stats["successful"] / max(1, self.stats["total_patient_sentences"])) * 100
        pbar.write(f"\nInterim Stats ({self.stats['total_patient_sentences']} sentences):")
        pbar.write(f"Success rate: {success_rate:.1f}% ({self.stats['successful']}/{self.stats['total_patient_sentences']})")
        pbar.write(f"Avg time: {self.stats['total_time']/max(1, self.stats['total_patient_sentences']):.1f}s")
        pbar.write("")

if __name__ == "__main__":
    print("Starting Zero-Shot Aphasia Corrector...")

    corrector = ZeroShotAphasiaCorrector(k=6)

    corrector.process_file("your_input_file", "your_output_file.json")

    print("\nZero-shot processing complete!")
