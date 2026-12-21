import random
import re
import csv
import os

class SpanishDyslexiaGenerator:

    ACCENT_REMOVE = {
        'á': 'a',
        'é': 'e',
        'í': 'i',
        'ó': 'o',
        'ú': 'u',
        'Á': 'A',
        'É': 'E',
        'Í': 'I',
        'Ó': 'O',
        'Ú': 'U'
    }

    def __init__(self, overall_error_rate=0.30, fuse_prob=0.02, split_prob=0.01):
        self.overall_error_rate = overall_error_rate
        self.fuse_prob = fuse_prob
        self.split_prob = split_prob

        self.error_types = [
            "omission",
            "insertion",
            "transposition",
            "duplication",
            "b_v_confusion",
            "ll_y_confusion",
            "g_j_confusion",
            "c_s_z_confusion",
            "silent_h",
            "accent_error",
            "nasal_shift",
            "liquids_meta",
            "vowel_shift",
            "truncation"
        ]

        self.weights = [
            22,  # omission
            12,  # insertion
            18,  # transposition
            8,   # duplication
            10,  # b/v
            8,   # ll/y
            7,   # g/j
            7,   # c/s/z
            5,   # h
            8,   # accent
            5,   # nasal
            5,   # liquids
            5,   # vowel
            3    # truncation
        ]

        self.error_functions = {
            "omission": self.omission,
            "insertion": self.insertion,
            "transposition": self.transposition,
            "duplication": self.duplication,
            "b_v_confusion": self.b_v_confusion,
            "ll_y_confusion": self.ll_y_confusion,
            "g_j_confusion": self.g_j_confusion,
            "c_s_z_confusion": self.c_s_z_confusion,
            "silent_h": self.silent_h,
            "accent_error": self.accent_error,
            "nasal_shift": self.nasal_shift,
            "liquids_meta": self.liquids_meta,
            "vowel_shift": self.vowel_shift,
            "truncation": self.truncation
        }

    def omission(self, token):
        if len(token) <= 3:
            return token

        pos = random.randint(1, len(token) - 2)

        return token[:pos] + token[pos + 1:]

    def insertion(self, token):
        letters = "abcdefghijklmnñopqrstuvwxyz"

        pos = random.randint(1, len(token))

        return (token[:pos] + random.choice(letters) + token[pos:])

    def transposition(self, token):
        if len(token) <= 3:
            return token

        pos = random.randint(0, len(token) - 2)
        chars = list(token)
        chars[pos], chars[pos + 1] = (chars[pos + 1], chars[pos])

        return "".join(chars)

    def duplication(self, token):
        if len(token) < 2:
            return token

        pos = random.randint(0, len(token) - 1)

        return (token[:pos] + token[pos] + token[pos:])

    def b_v_confusion(self, token):
        if 'b' in token:
            return token.replace('b', 'v', 1)
        if 'v' in token:
            return token.replace('v', 'b', 1)
        return token

    def ll_y_confusion(self, token):
        if 'll' in token:
            return token.replace('ll', 'y', 1)
        if 'y' in token:
            return token.replace('y', 'll', 1)
        return token

    def g_j_confusion(self, token):
        if 'ge' in token:
            return token.replace('ge', 'je', 1)
        if 'gi' in token:
            return token.replace('gi', 'ji', 1)
        if 'je' in token:
            return token.replace('je', 'ge', 1)
        if 'ji' in token:
            return token.replace('ji', 'gi', 1)
        return token

    def c_s_z_confusion(self, token):
        if 'ce' in token:
            return token.replace('ce', 'se', 1)
        if 'ci' in token:
            return token.replace('ci', 'si', 1)
        if 'z' in token:
            return token.replace('z', 's', 1)
        if 's' in token:
            return token.replace('s', 'c', 1)
        return token

    def silent_h(self, token):
        if token.startswith('h'):
            return token[1:]
        if token.startswith(('a', 'e', 'i', 'o', 'u')):
            return 'h' + token
        return token

    def accent_error(self, token):
        for accented, plain in self.ACCENT_REMOVE.items():
            if accented in token:
                return token.replace(accented, plain, 1)

        return token

    def nasal_shift(self, token):
        if 'mb' in token:
            return token.replace('mb', 'nb', 1)
        if 'mp' in token:
            return token.replace('mp', 'np', 1)
        if 'nv' in token:
            return token.replace('nv', 'mb', 1)
        return token

    def liquids_meta(self, token):
        if 'bl' in token:
            return token.replace('bl', 'lb', 1)
        if 'br' in token:
            return token.replace('br', 'rb', 1)
        if 'pl' in token:
            return token.replace('pl', 'lp', 1)
        if 'pr' in token:
            return token.replace('pr', 'rp', 1)
        return token

    def vowel_shift(self, token):
        if 'ue' in token:
            return token.replace('ue', 'u', 1)
        if 'ie' in token:
            return token.replace('ie', 'i', 1)
        if 'io' in token:
            return token.replace('io', 'eo', 1)

        vowels = "aeiou"
        positions = [i for i, c in enumerate(token) if c.lower() in vowels]

        if positions:
            pos = random.choice(positions)
            replacement = random.choice(vowels)
            token = (token[:pos] + replacement + token[pos + 1:])
        return token

    def truncation(self, token):
        endings = [
            "ción",
            "ciones",
            "dad",
            "dades",
            "mente",
            "ado",
            "ido"
        ]

        for ending in endings:
            if token.endswith(ending):
                cut = max(1, len(ending) // 2)
                return token[:-cut]
        return token

    def mutate_spaces(self, words):
        output = []
        i = 0
        while i < len(words):
            word = words[i]
            dice = random.random()

            if (dice < self.split_prob and len(word) > 6):
                split_point = random.randint(2, len(word) - 2)

                output.append(word[:split_point])
                output.append(word[split_point:])
                i += 1

            elif (dice < self.split_prob + self.fuse_prob and i < len(words) - 1):
                output.append(word + words[i + 1])
                i += 2
            else:
                output.append(word)
                i += 1
        return output

    def apply_errors(self, token):
      error_rate = self.overall_error_rate

      if len(token) > 7:
        error_rate += 0.10

      if len(token) > 10:
        error_rate += 0.15

      if random.random() >= error_rate:
        return token, []

      applied_errors = []

      n_errors = random.choices([1, 2, 3], weights=[75, 20, 5])[0]

      for _ in range(n_errors):

        error_name = random.choices(
            self.error_types,
            weights=self.weights,
            k=1
        )[0]

        before = token
        after = self.error_functions[error_name](token)

        if after != before:
            token = after
            applied_errors.append(error_name)

      return token, applied_errors

    def generate(self, sentence):

      tokens = re.findall(r"\w+|[^\w\s]", sentence, flags=re.UNICODE)

      processed = []
      annotations = []

      word_index = 0

      for token in tokens:

        if token.isalpha():

            original = token

            corrupted, errors = self.apply_errors(token)

            processed.append(corrupted)

            if errors:
                annotations.append({
                    "word_index": word_index,
                    "original": original,
                    "corrupted": corrupted,
                    "categories": errors
                })

            word_index += 1

        else:
            processed.append(token)

      text = " ".join(processed)

      text = re.sub(
        r"\s+([.,;:!?])",
        r"\1",
        text
      )

      word_tokens = text.split()
      word_tokens = self.mutate_spaces(word_tokens)

      final_sentence = " ".join(word_tokens)

      return {"clean": sentence, "dyslexic": final_sentence, "errors": annotations}

    def generate_from_file(self, input_txt_path, output_dataset_path, annotation_path):

      if not os.path.exists(input_txt_path):
        raise FileNotFoundError(f"{input_txt_path} not found")

      with open(input_txt_path, "r", encoding="utf-8") as infile:
        sentences = [line.strip() for line in infile if line.strip()]

      with open(output_dataset_path, "w", newline="", encoding="utf-8") as pair_file, \
         open(annotation_path, "w", newline="", encoding="utf-8") as ann_file:

        pair_writer = csv.writer(pair_file)
        ann_writer = csv.writer(ann_file)

        pair_writer.writerow(["text_dislexico", "text_limpio"])

        ann_writer.writerow(["sentence_id", "word_index", "original_word", "corrupted_word", "error_type"])

        for sentence_id, clean_sentence in enumerate(sentences):

            result = self.generate(clean_sentence)

            pair_writer.writerow([result["dyslexic"], result["clean"]])

            for error in result["errors"]:

                for category in error["categories"]:

                  ann_writer.writerow([sentence_id, error["word_index"], error["original"], error["corrupted"], category])

      print(f"Sentence pairs saved to: {output_dataset_path}")
      print(f"Annotations saved to: {annotation_path}")

if __name__ == "__main__":
    generator = SpanishDyslexiaGenerator(overall_error_rate=0.30)
    generator.generate_from_file("clean_sentences_1000.txt", "dyslexia_parallel_corpus.csv", "error_annotations.csv")
