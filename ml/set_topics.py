
import json

TOPICS = {
    'love': ['country-2', 'country-3', 'country-5', 'pop-0', 'pop-5', 'rb-0', 'rb-1', 'rb-5', 'rb-7', 'rock-0'],
    'life': ['country-4', 'pop-1', 'rb-4', 'rock-5'],
    'nature': ['country-1', 'pop-6', 'rock-7'],
    'faith': ['country-7', 'pop-7'],
    'small town': ['country-6'],
    'desire and dance': ['pop-3', 'rb-2', 'rock-3'],
    'death and war': ['pop-2', 'rock-1', 'rock-2'],
    'storytelling': ['country-0', 'pop-4', 'rock-6'],
}

with open('clusters.json', encoding='utf-8') as f:
    clusters = json.load(f)

lookup = {c: topic for topic, ids in TOPICS.items() for c in ids}
for key, info in clusters.items():
    info['topic'] = lookup.get(key, '')

with open('clusters.json', 'w', encoding='utf-8') as f:
    json.dump(clusters, f, indent=2, ensure_ascii=False)

kept = sum(v['size'] for v in clusters.values() if v['topic'])
total = sum(v['size'] for v in clusters.values())
print(f"named {sum(1 for v in clusters.values() if v['topic'])} of {len(clusters)} clusters")
print(f"songs kept: {kept:,} of {total:,}")
print("dropped clusters:", [k for k, v in clusters.items() if not v['topic']])