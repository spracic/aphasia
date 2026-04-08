import re

input_file = "your_file.txt"
output_file = "clean_text.txt"

pattern = r"""
    \[.*?\]              |   # remove [ ... ]
    \(.*?\)              |   # remove ( ... )
    ∬                    |   # remove ∬
    →                    |   # remove →
    ↓                    |   # remove ↓
    ↑                    |   # remove ↑
    (?<![A-Z]):          |   # remove : if not preceded by a capital letter
    &=[^\s]*             |   # remove &= and attached text
    &\*[^\s]*            |   # remove &* and attached text
    &~[^\s]*             |   # remove &~ and attached text
    &-[^\s]*             |   # remove &- and attached text
    \+\S+                |   # remove +something
    \b\S*@\S*\b          |   # remove words containing @
    0                    |   # remove digit 0
    xxx                  |   # remove xxx
    \^                   |   # remove caret ^
    \+                   |   # remove +
"""

with open(input_file, "r", encoding="utf-8") as infile, \
     open(output_file, "w", encoding="utf-8") as outfile:

    for line in infile:
        if any(line.startswith(prefix) for prefix in ["PAR:", "INV:", "INF:", "INF1:", "INF2:", "INV1:", "INV2:"]):

            line = line.replace("<", "").replace(">", "")

            cleaned = re.sub(pattern, "", line, flags=re.VERBOSE)

            cleaned = re.sub(r"\s+", " ", cleaned).strip()

            outfile.write(cleaned + "\n")

print("Cleaning complete")
