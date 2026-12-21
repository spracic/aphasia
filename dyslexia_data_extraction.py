import re
from collections import Counter

def extract_and_score_sentences(input_txt_path, output_clean_path, target_count=1000):
    """
    Parses a text file, filters out script artifacts, scores sentences based on
    dyslexia-vulnerable linguistic patterns, and saves the top 1000 sentences.
    """
    with open(input_txt_path, 'r', encoding='utf-8') as f:
        raw_lines = f.readlines()

    valid_sentences = []

    vulnerable_patterns = re.compile(r'[bvcshgjzñx]|dre|ble|tra|rre|mb|nv|mp', re.IGNORECASE)

    for line in raw_lines:
        clean_line = line.strip()

        if not clean_line:
            continue
        if clean_line.startswith('-'):
            clean_line = clean_line[1:].strip()
        if len(clean_line.split()) < 4 or len(clean_line.split()) > 15:
            continue
        if any(char in clean_line for char in ['?', '¿', '!', '¡', ':', '"']):
            clean_line = re.sub(r'[¡!¿?:]', '', clean_line).strip()
            if len(clean_line.split()) < 4:
                continue

        linguistic_traps = len(vulnerable_patterns.findall(clean_line))
        long_words = sum(1 for word in clean_line.split() if len(word) > 7)

        total_suitability_score = linguistic_traps + (long_words * 3)

        if clean_line not in [s[1] for s in valid_sentences]:
            valid_sentences.append((total_suitability_score, clean_line))

    valid_sentences.sort(key=lambda x: x[0], reverse=True)
    top_sentences = [sentence[1] for sentence in valid_sentences[:target_count]]

    with open(output_clean_path, 'w', encoding='utf-8') as out_f:
        out_f.write("\n".join(top_sentences))

    print(f"Successfully extracted {len(top_sentences)} perfect sentences into '{output_clean_path}'")

if __name__ == "__main__":
    extract_and_score_sentences(
        input_txt_path="es-2.txt", #can be replaced with any spanish dataset of your choosing
        output_clean_path="clean_sentences_1000.txt",
        target_count=1000
    )
