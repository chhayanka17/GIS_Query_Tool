import time
import csv
import json

import ollama

from llm_parser import SYSTEM as PROMPT_C, MODEL
from query_engine import run_query

FORMAT = """Return ONLY JSON with these keys:
- "target": the layer the user wants to see
- "near": another layer the target is compared against, or null
- "distance_m": distance in metres as a number, or null if "near" is null
- "mode": "within" or "beyond"
"""
PROMPT_A = "You convert a question about a map into a JSON request.\n" + FORMAT
PROMPT_B = PROMPT_A + "Layers available: roads, schools, water, hospitals.\n"
PROMPTS = {
    "A: format only": PROMPT_A,
    "B: + layer names": PROMPT_B,
    "C: + examples": PROMPT_C,
}

def S(t, n=None, d=None, m="within"):
    return {"target": t, "near": n, "distance_m": d, "mode": m}

# (question, correct spec). None = should be rejected (layer does not exist)
TESTS = [
    ("list every hospital", S("hospitals")),
    ("show all schools", S("schools")),
    ("schools within 20 meters of a road", S("schools", "roads", 20)),
    ("schools within 200 meters of water", S("schools", "water", 200)),
    ("hospitals within 100 m of a road", S("hospitals", "roads", 100)),
    ("hospitals within half a kilometre of water", S("hospitals", "water", 500)),
    ("water bodies within 1 km of schools", S("water", "schools", 1000)),
    ("schools that are more than 300 m away from water", S("schools", "water", 300, "beyond")),
    ("hospitals more than 1 km from any school", S("hospitals", "schools", 1000, "beyond")),
    ("roads within 100 meters of hospitals", S("roads", "hospitals", 100)),
    ("schools farther than 2 kilometres from every hospital", S("schools", "hospitals", 2000, "beyond")),
    ("hospitals near water, within 250 m", S("hospitals", "water", 250)),
    ("water bodies more than 500 meters away from roads", S("water", "roads", 500, "beyond")),
    ("show parks near roads", None),
    ("restaurants within 100 m of schools", None),
        ("schools next to a road, say 30 meters", S("schools", "roads", 30)),
    ("hospitals within a mile of water", S("hospitals", "water", 1609)),
    ("schools that are not close to any hospital, over 3 km away", S("schools", "hospitals", 3000, "beyond")),
    ("scools within 100 meters of roads", S("schools", "roads", 100)),
    ("hospitals less than 2 km from a lake", S("hospitals", "water", 2000)),
    ("water bodies at least 1 km from every road", S("water", "roads", 1000, "beyond")),
    ("show me the schools", S("schools")),
    ("schools within 50 m of a hospital", S("schools", "hospitals", 50)),
    ("hospitals near schools", None),   # no distance given, should be rejected
    ("schools within 100 m of roads and more than 300 m from water", None),   # two conditions, not supported yet
]

def ask(prompt, question):
    for attempt in range(3):
        try:
            resp = ollama.chat(
                model=MODEL,
                messages=[{"role": "system", "content": prompt},
                          {"role": "user", "content": question}],
                format="json",
                options={"temperature": 0},
            )
            return json.loads(resp["message"]["content"])
        except json.JSONDecodeError:
            return None          # model gave malformed JSON: a real failure
        except Exception as e:
            print("   model call failed:", repr(e), "- retrying in 5 s")
            time.sleep(5)
    raise RuntimeError("Model unavailable. Check that the Ollama app is running, then rerun.")

def result_ids(spec):
    """Set of matching feature ids, or None if the query is rejected."""
    if spec is None:
        return None
    try:
        return set(run_query(spec).index)
    except Exception:
        return None
print("Checking correct queries...")
gold_cache = {}
for q, gold in TESTS:
    if gold is None:
        gold_cache[q] = None
        continue
    ids = run_query(gold).index      # no try/except, so a real error will show
    gold_cache[q] = set(ids)
    print(len(ids), "results <-", q)
print()

rows = []
scores = {name: 0 for name in PROMPTS}

for q, gold in TESTS:
    gold_ids = gold_cache[q]
    for name, prompt in PROMPTS.items():
        pred = ask(prompt, q)
        ok = result_ids(pred) == gold_ids
        scores[name] += ok
        rows.append([q, name, "PASS" if ok else "FAIL", json.dumps(pred)])
        print(("PASS" if ok else "FAIL"), "|", name, "|", q, "|", pred)

with open("results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["question", "prompt", "result", "model_output"])
    w.writerows(rows)

print("\n===== ACCURACY =====")
for name, s in scores.items():
    print(f"{name}: {s}/{len(TESTS)} = {100 * s / len(TESTS):.0f}%")