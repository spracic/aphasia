import pandas as pd
import language_tool_python

print("Initializing LanguageTool for Spanish...")
tool = language_tool_python.LanguageTool('es')

def process_dyslexic_csv(input_csv_path: str, output_csv_path: str):
    try:
        df = pd.read_csv(input_csv_path)
    except FileNotFoundError:
        print(f"Error: The file {input_csv_path} was not found.")
        return

    if 'text_dislexico' not in df.columns:
        print("Error: The CSV file must contain a column named 'sentence'.")
        return

    corrected_sentences = []
    error_logs = []

    print(f"\nProcessing {len(df)} sentences...")

    for index, row in df.iterrows():
        raw_sentence = str(row['text_dislexico']).strip()

        matches = tool.check(raw_sentence)

        log_messages = []
        for match in matches:
            error_text = match.sentence[match.offset : match.offset + match.error_length]
            log_messages.append(f"[{error_text}]: {match.message}")

        fixed_sentence = language_tool_python.utils.correct(raw_sentence, matches)

        corrected_sentences.append(fixed_sentence)
        error_logs.append(" | ".join(log_messages) if log_messages else "No errors found")

        print(f"Row {index + 1} processed.")

    df['corrected_sentence'] = corrected_sentences
    df['error_analysis'] = error_logs

    df.to_csv(output_csv_path, index=False)
    print(f"\n[SUCCESS] Processing complete. Results saved to: {output_csv_path}")

input_file = "dyslexia_parallel_corpus.csv"
output_file = "corrected_sentences.csv"

process_dyslexic_csv(input_file, output_file)

tool.close()
