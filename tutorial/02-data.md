# Chapter 2: data

Training data is where most of the quiet mistakes live. A model that has seen its own test questions looks brilliant and learns
nothing, a corpus with silent duplicates wastes the budget, and a window that cuts stories short changes what "a story" means to
the model. This chapter builds the pipeline that turns TinyStories into a stream of token ids, and shows what each guard step
actually caught.

The pipeline lives in `learn/common/data.py` and runs as one command, `python -m learn.common.prepare`. It downloads parquet
shards at a pinned dataset revision, cleans whitespace, drops empty rows and exact duplicates, trains the tokenizer on the
training stories only, tokenises everything, and writes one flat `uint16` file per split with an end-of-text token after every
story. Training then samples random windows from that file, as nanoGPT does. Nothing clever, and every step hashes its output into a
manifest and a run record.

The guards earned their keep immediately. Reading the first train shard until 200,000 stories were kept, the pipeline dropped
3,245 rows: 45 were empty, 2,500 were duplicates within the training split, and 700 were identical to a story in the *validation*
split (claim C-OURS-004). Those 700 would have trained the model on text it is later scored on. A 0.35% leak is small, yet it is
exactly the kind of leak that makes a comparison between two models look more different than it is, and it was invisible until we
looked.

A second measurement shapes the whole project. Under our tokenizer the validation stories average 212 tokens with a median of 185,
and 94.3% of them are longer than 128 tokens (claim C-OURS-003). The NCM paper's TinyStories model generates a fixed 128 tokens, and
its samples show stories cut mid-sentence. So whatever window the NCM arm trains on, the autoregressive arm must see the same
window, or the comparison will measure the window rather than the architecture.

Two cautions travel with the data. TinyStories is released under CDLA-Sharing-1.0, which governs redistributing the data and
derivatives of it, so we keep processed shards out of git and store hashes instead. And its stories were written by hosted language
models, which is the provenance of every number we report on it.

## What you should observe
- `manifests/tinystories-vocab8192.json` lists the file hashes, story and token counts (44.3M train tokens from 200k stories,
  4.7M validation tokens from 21,990), the dataset revision and the licence.
- `python -m learn.common.length_stats --stream data/tokenized/val.bin` prints the length statistics above.
- Rerunning `prepare` reproduces the same tokenizer hash.

## Exercises
1. Change `--max-train-stories` and watch the dropped-row counts. Does the share of validation duplicates stay near 0.35%?
2. Windows are drawn at random positions, so a window can start mid-story and cross an end-of-text token. What does the model learn
   from such a window, and why is that acceptable here but not for the fixed-length NCM blocks?
3. Write a test that fails if any validation story appears in the training stream. (Hint: `tests/test_bpe.py` already tests the
   function that does the filtering; test the output files.)
