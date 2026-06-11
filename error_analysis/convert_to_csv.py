import re

import pandas as pd

input_path = "error_analysis/slurm-538867.out"
output_path = "error_analysis/formatted.csv"

EXPECTED_COLUMNS = [
    "prompt",
    "incongruity_score",
    "actual",
    "classified",
    "classification",
]


LINE_RECORD_PATTERN = re.compile(
    r"^(?P<prompt>.+?)\s+(?P<incongruity_score>-?\d+(?:\.\d+)?)\s+"
    r"(?P<actual>[01])\s+(?P<classified>[01])\s+"
    r"(?P<classification>[A-Za-z]+)\s*$"
)


with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
    lines = [line.strip() for line in f if line.strip()]

rows = []
for line in lines:
    if line.lower() == "prompt incongruity_score actual classified classification":
        continue

    match = LINE_RECORD_PATTERN.match(line)
    if not match:
        continue

    row = match.groupdict()
    rows.append(row)

df = pd.DataFrame(rows, columns=EXPECTED_COLUMNS)
df.to_csv(output_path, index=False)
