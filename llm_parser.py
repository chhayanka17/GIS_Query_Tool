import json
import ollama

MODEL = "qwen2.5:3b"

SYSTEM = """You convert a question about a map into a JSON request.
Layers available: roads, schools, water, hospitals.
Return ONLY JSON with these keys:
- "target": the layer the user wants to see
- "near": another layer the target is compared against, or null
- "distance_m": distance in metres as a number, or null if "near" is null
- "mode": "within" or "beyond"

Examples:
Question: show all hospitals
{"target": "hospitals", "near": null, "distance_m": null, "mode": "within"}
Question: schools within 100 meters of roads
{"target": "schools", "near": "roads", "distance_m": 100, "mode": "within"}
Question: hospitals more than 1 km away from water bodies
{"target": "hospitals", "near": "water", "distance_m": 1000, "mode": "beyond"}
Question: water bodies close to schools, within 2 km
{"target": "water", "near": "schools", "distance_m": 2000, "mode": "within"}
"""

def parse_question(question):
    resp = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ],
        format="json",
        options={"temperature": 0},
    )
    return json.loads(resp["message"]["content"])

if __name__ == "__main__":
    from query_engine import run_query

    questions = [
        "show all schools",
        "schools within 50 meters of a road",
        "hospitals within half a kilometre of water",
        "schools that are more than 300 m away from water bodies",
        "show parks near roads",   # no parks layer, should be rejected
    ]
    for q in questions:
        spec = parse_question(q)
        print("\nQ:", q)
        print("JSON:", spec)
        try:
            print("Results:", len(run_query(spec)))
        except Exception as e:
            print("REJECTED:", e)