import gzip
import json

file_path = r"C:\Users\lauto\Documents\DTUMaster\SEM3\Computational tools for data science\Code\data\deduplicated_final_data_categorized.jsonl.gz"

with gzip.open(file_path, "rt", encoding="utf-8") as file:
    data = [json.loads(line) for line in file if line.strip()]

print(json.dumps(data[5], indent=4))