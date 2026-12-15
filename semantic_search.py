"""Offline semantic document search demo for eight fictional workshop descriptions."""
from __future__ import annotations
import math
import re
from dataclasses import dataclass
from typing import Dict, List

@dataclass
class Document:
    title: str
    category: str
    date: str
    text: str

DOCUMENTS = [
    Document("Python for Beginners", "Programming", "2026-01-12",
             "Learn Python basics, variables, loops, functions and simple programs."),
    Document("Building Web Applications", "Web Development", "2026-01-18",
             "Create websites using HTML CSS JavaScript and basic frontend concepts."),
    Document("Introduction to Data Science", "Data Science", "2026-02-03",
             "Explore datasets, data cleaning, charts and introductory analysis."),
    Document("Machine Learning Foundations", "Artificial Intelligence", "2026-02-10",
             "Understand supervised learning, prediction models and model evaluation."),
    Document("Cybersecurity Essentials", "Security", "2026-02-17",
             "Learn password safety, phishing awareness, secure browsing and online protection."),
    Document("Cloud Computing Basics", "Cloud", "2026-03-02",
             "Understand cloud services, virtual machines, storage and deployment."),
    Document("UI UX Design Workshop", "Design", "2026-03-09",
             "Practice user interface design, wireframes, usability and user experience."),
    Document("Internet of Things Lab", "Electronics", "2026-03-16",
             "Connect sensors and devices, collect readings and build simple IoT projects."),
]

# Small concept dictionary: a transparent, offline stand-in for a learned embedding model.
CONCEPTS = {
    "python": "programming", "coding": "programming", "program": "programming",
    "software": "programming", "loops": "programming", "functions": "programming",
    "website": "web", "websites": "web", "frontend": "web", "html": "web",
    "javascript": "web", "css": "web", "web": "web",
    "dataset": "data", "datasets": "data", "analysis": "data", "charts": "data",
    "cleaning": "data", "data": "data",
    "prediction": "ml", "learning": "ml", "models": "ml", "model": "ml",
    "supervised": "ml", "machine": "ml", "artificial": "ml", "intelligence": "ml",
    "phishing": "security", "password": "security", "protection": "security",
    "secure": "security", "cybersecurity": "security", "safety": "security",
    "cloud": "cloud", "virtual": "cloud", "deployment": "cloud", "storage": "cloud",
    "wireframes": "design", "usability": "design", "interface": "design",
    "design": "design", "experience": "design", "user": "design",
    "sensors": "iot", "devices": "iot", "iot": "iot", "readings": "iot",
    "electronics": "iot",
}
STOP = {"a","an","the","and","or","to","of","for","in","using","with","basic","basics","learn","introductory"}

def tokens(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP]

def lexical_score(query: str, document: str) -> float:
    q, d = set(tokens(query)), set(tokens(document))
    return len(q & d) / max(1, len(q))

def embed(text: str) -> Dict[str, float]:
    vec: Dict[str, float] = {}
    for word in tokens(text):
        concept = CONCEPTS.get(word, word)
        vec[concept] = vec.get(concept, 0.0) + 1.0
    return vec

def cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
    keys = set(a) | set(b)
    dot = sum(a.get(k, 0.0) * b.get(k, 0.0) for k in keys)
    na = math.sqrt(sum(v*v for v in a.values()))
    nb = math.sqrt(sum(v*v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0

def semantic_search(query: str, documents=DOCUMENTS, limit: int = 3):
    qv = embed(query)
    ranked = []
    for doc in documents:
        score = cosine(qv, embed(doc.title + " " + doc.text + " " + doc.category))
        ranked.append((score, doc))
    return sorted(ranked, key=lambda x: x[0], reverse=True)[:limit]

def vector_metrics_demo():
    query = (1, 0)
    candidates = [(1, 1), (0, 1)]
    def dot(a,b): return sum(x*y for x,y in zip(a,b))
    def norm(a): return math.sqrt(dot(a,a))
    rows = []
    for v in candidates:
        cos = dot(query,v)/(norm(query)*norm(v))
        dist = math.sqrt(sum((x-y)**2 for x,y in zip(query,v)))
        rows.append({"vector": v, "cosine_similarity": round(cos, 4), "euclidean_distance": round(dist, 4)})
    return rows

def main():
    print("Semantic Document Search Engine (offline demo)")
    print("Enter a query, or type exit.")
    while True:
        query = input("\\nSearch: ").strip()
        if query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not query:
            print("Please enter a search query.")
            continue
        results = semantic_search(query)
        print("\\nTop matches:")
        for score, doc in results:
            print(f"- {doc.title} | {doc.category} | {doc.date} | score={score:.3f}")
            print(f"  {doc.text}")

if __name__ == "__main__":
    main()
