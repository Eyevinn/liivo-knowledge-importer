# Liivo Knowledge importer

The import job behind **Liivo Knowledge**: it reads documents from an S3-compatible bucket (for example MinIO) or a folder, splits them into chunks, turns the chunks into embeddings with the AI provider you chose, and writes them to a pgvector database. It runs as a Python job on Liivo Cloud (the platform's Python job runner clones this repository and runs `main.py`), in **your own workspace**, so your documents and vectors stay there. Nothing is sent anywhere except the text to the embedding provider you configured, with your own key.

It is open source and does not need Liivo Knowledge: any pgvector database and any S3-compatible bucket will do.

## What it does
- Reads `pdf`, `txt`, `md`, `markdown`, `csv` and `json` files (up to 50 MB each; PDFs up to 1000 pages and 10 million characters).
- Chunks by paragraph, then sentence, then hard wrap (1200 characters, 150 overlap).
- Embeds with an OpenAI-style `POST /embeddings`: Berget AI, Mistral AI or OpenAI. Models whose name contains `e5` get the `passage: ` prefix, as those models expect.
- Writes to pgvector with Swedish full-text search next to the vectors (hybrid search). The model and dimension are fixed per collection: changing the model needs a re-index.
- Is **incremental**: files are compared by SHA-256, changed files are re-indexed, removed files are removed, unchanged files are skipped. One bad file never stops the rest.
- Prints one summary line, for example `{"added":2,"updated":1,"removed":0,"unchanged":3,"failed":[]}` (totals; with several collections it also has `"collections": {"hr": {...}, ...}` with the same counts per collection): counts and file names only, never document text, keys, response bodies or addresses. Exit code 0 when all went well, 1 when a file failed, 2 for a missing setting (named), 3 for an unexpected error (only its type is printed).

## Settings
The job runner injects the workspace's parameter store as environment variables.

| Setting | Meaning |
|---|---|
| `DATABASE_URL` | pgvector database, `postgres://user:password@host:5432/db` |
| `COLLECTION` | name of the collection when `COLLECTIONS` is not set (default `default`) |
| `COLLECTIONS` | comma-separated collection names (at most 20; `default` is always included). The first part of a file's key is its collection: `hr/policy.md` goes to `hr`, a file without a prefix goes to `default`, a prefix that is not listed is ignored. Each collection is imported into its own tables in one run. Not set: the old single-collection mode, every file goes to `COLLECTION` |
| `EMBEDDING_PROVIDER` | `berget`, `mistral` or `openai` |
| `EMBEDDING_MODEL` | for example `intfloat/multilingual-e5-large` |
| `EMBEDDING_DIMENSION` | the model's vector size, for example `1024` |
| `EMBEDDING_API_KEY` | your key with that provider |
| `SOURCE_S3_ENDPOINT`, `SOURCE_S3_BUCKET`, `SOURCE_S3_ACCESS_KEY`, `SOURCE_S3_SECRET_KEY`, `SOURCE_S3_PREFIX` | the bucket to read from (`http://` or `https://` endpoint; prefix optional) |
| `SOURCE_DIR` | read from a folder instead (tests and local runs) |

## Run locally
```
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```
The tests use a local stand-in for the embedding provider and an in-memory store, so they need no network and no database.

## Tables
`collections(name, model, dimension)`, and per collection `<name>_docs(source, hash)` and `<name>_chunks(id, source, ord, content, embedding vector(N), tsv tsvector)` with a GIN index on `tsv` and an HNSW index on `embedding` (for dimensions up to 2000). Documents are written by this job and read by the Liivo Knowledge query service; keep the schema in step if you change either.

## Security notes
- Settings come from the environment; nothing is read from the documents themselves.
- The folder source never follows links or leaves its folder.
- Reads are capped at the file-size limit even if a source lies about a file's size.
- PDFs are read in a **separate process** with a 120 second time limit and a 2 GiB memory limit (where the platform enforces it, i.e. Linux). Text is counted as it is produced and stops at 10 million characters, and PDFs over 1000 pages are refused. A hostile or broken PDF can only cost its own process, which is killed on timeout or dies when it runs out of memory; the job reports that file as failed and carries on. Other file types are plain text and are bounded by the size limit.

## License
MIT. See `LICENSE`.
