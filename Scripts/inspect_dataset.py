from pathlib import Path
from collections import Counter, defaultdict
import csv
import sys
import xml.etree.ElementTree as ET

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Dataset")

def local_name(tag):
    return tag.rsplit("}", 1)[-1]

def fields(element):
    result = {
        local_name(k): v
        for k, v in element.attrib.items()
    }
    for child in element:
        if child.text and child.text.strip():
            result[local_name(child.tag)] = child.text.strip()
    return result

xml_files = sorted(root.rglob("*.xml"))
wav_files = list(root.rglob("*.wav"))

print("XML files:", len(xml_files))
print("WAV files:", len(wav_files))

if not xml_files:
    raise SystemExit("No XML files found. Check your dataset path.")

tag_counts = Counter()
style_counts = Counter()
by_subset = defaultdict(Counter)
records = []
examples = []

for path in xml_files:
    try:
        tree = ET.parse(path)
    except ET.ParseError as error:
        print("Invalid XML:", path, error)
        continue

    parts = path.relative_to(root).parts
    subset = parts[0] if len(parts) > 1 else "root"

    for element in tree.iter():
        tag_counts[local_name(element.tag)] += 1
        data = fields(element)

        if "excitationStyle" not in data:
            continue

        style = str(data["excitationStyle"]).strip()
        style_counts[style] += 1
        by_subset[subset][style] += 1

        if len(examples) < 5:
            examples.append((str(path), data))

        records.append({
            "xml_file": str(path),
            "subset": subset,
            "excitation_style": style,
            "expression_style": data.get("expressionStyle", ""),
            "onset_sec": data.get("onsetSec", ""),
            "offset_sec": data.get("offsetSec", ""),
            "pitch": data.get("pitch", "")
        })

print("\nMost common XML tags:")
for tag, count in tag_counts.most_common(20):
    print(f"{tag:30s} {count}")

print("\nRaw excitationStyle values:")
for style, count in style_counts.most_common():
    print(f"{style!r:20s} {count}")

print("\nCounts by top-level folder:")
for subset, counts in sorted(by_subset.items()):
    print(subset, dict(counts))

print("\nExample annotated elements:")
for path, data in examples:
    print("\nFILE:", path)
    print(data)

out = Path("Results")
out.mkdir(exist_ok=True)

with (out / "annotation_inventory.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "xml_file", "subset", "excitation_style",
            "expression_style", "onset_sec",
            "offset_sec", "pitch"
        ]
    )
    writer.writeheader()
    writer.writerows(records)

print("\nSaved Results/annotation_inventory.csv")
print("Records containing excitationStyle:", len(records))
