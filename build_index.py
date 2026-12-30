"""Build everything the app needs: download the filings, chunk them, embed them.

Run from the project root: python build_index.py
Safe to run again. Filings already on disk aren't downloaded twice.
"""
import json

from src import chunker, config, downloader, embedder, vectorstore


def main():
    if not downloader.MANIFEST_PATH.exists():
        downloader.download_filings()
    chunker.build_chunks()
    chunks = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))

    print("Loading the embedding model. The first time, this downloads about 130 MB.")
    limit = embedder.load_model().max_seq_length
    longest = max(embedder.count_tokens(embedder.text_to_embed(c)) for c in chunks)
    if longest > limit:
        # The model silently ignores anything past its limit, so stop instead.
        raise SystemExit(f"The longest chunk is {longest} tokens and the model stops at {limit}.")

    print("Embedding the chunks. This takes a minute or two.")
    print(f"Done. {vectorstore.index_chunks(chunks)} chunks in the index.")


if __name__ == "__main__":
    main()
