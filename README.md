# Semantic Document Search Engine

## Project overview
An offline, independent semantic document search demo built around eight fictional workshop descriptions. Each record contains a title, category, date, and description. The program ranks documents for a user query and displays the top matches.

## Requirements covered
1. Creates a search engine over eight fictional workshop descriptions.
2. Stores `title`, `category`, `date`, and description text for each record.
3. Compares lexical overlap with a small concept-based semantic representation for paraphrased queries.
4. Demonstrates three 2D vectors and compares cosine similarity with Euclidean distance.
5. Includes pseudocode for recording the embedding model in index metadata.
6. Provides three relevant example queries and one unrelated query.
7. Explains which fields belong in metadata versus searchable vector content.
8. Includes `evaluation.csv` for recording actual results after running tests.

## Important implementation note
This is a transparent, offline teaching demonstration. `embed()` uses a small hand-written concept dictionary; it is **not** a trained OpenAI or Gemini embedding model and does not call either service. The pseudocode below shows how a real embedding provider could be selected and recorded.

## Run
Requires Python 3.9 or newer. No third-party packages are required.

```bash
python semantic_search.py
```

Run tests:

```bash
python -m unittest -v
```

## Example queries
- Relevant: `coding and writing software programs`
- Relevant: `build a website with frontend tools`
- Relevant: `clean and analyze datasets`
- Unrelated: `astronomy telescope galaxies`

## Lexical match versus semantic match
A lexical matcher looks for shared words. For example, a query such as “coding and writing software programs” may have few exact words in a description titled “Python for Beginners”. A semantic representation can map related terms such as “coding”, “software”, and “programs” to a shared programming concept, allowing a related result to be found even when the wording differs. The included concept dictionary is only an illustrative approximation.

## 2D vector example
Query vector: `(1, 0)`

| Candidate | Cosine similarity | Euclidean distance |
|---|---:|---:|
| `(1, 1)` | 0.7071 | 1.0000 |
| `(0, 1)` | 0.0000 | 1.4142 |

Cosine similarity is higher for `(1, 1)`, and its Euclidean distance from the query is also smaller.

## OpenAI / Gemini embedding indexing pseudocode
```text
for each document:
    text = document.title + document.description
    vector = selected_embedding_provider.embed(text)
    record = {
        "id": document.id,
        "vector": vector,
        "metadata": {
            "title": document.title,
            "category": document.category,
            "date": document.date,
            "embedding_model": selected_model_name
        }
    }
    vector_database.upsert(record)

for each query:
    query_vector = selected_embedding_provider.embed(query)
    results = vector_database.search(query_vector, filter=optional_metadata_filter)
    return results
```
Store the vector and searchable text representation in the vector index. Store fields such as `title`, `category`, `date`, document ID, source, and `embedding_model` as metadata for display and filtering. The exact storage layout depends on the selected vector database.

## Test and evaluation
Run the test suite first. Then fill the `actual_result` column in `evaluation.csv` with the observed output. Do not mark tests as passed before executing them.

## Sample data
All eight workshop records are fictional and are defined in `semantic_search.py`. No external dataset is required.
