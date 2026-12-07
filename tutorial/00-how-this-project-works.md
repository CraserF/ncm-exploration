# Chapter 0: how this project keeps its promises

A research result is only as good as your ability, six months later, to say what produced it. Anyone who has trained a small
model knows the failure: a loss curve you liked, a checkpoint with a vague name, a number in a draft that you can no longer
trace to a run, and a paper you cited for a figure that, when you reopen it, says something slightly different. This
project is built so that none of those can happen quietly, and the machinery that prevents them is small enough to read in
an afternoon. You will use it in every later chapter, so it comes first.

The machinery answers three questions. *Where did this fact come from?* is answered by the **source registry**,
`refs/sources.yaml`, which lists every paper, repository, blog post and model we rely on. What makes it useful is one field
that most bibliographies lack: `status`, which says how far we actually checked the source, on a scale from `UNVERIFIED` (we
only know it exists) through `SUMMARISED` (a tool read it for us, so its numbers are second-hand) to `PDF-READ` and
`CODE-READ` (a person or an assistant read the raw text or code) and finally `REPRODUCED`. A `coverage` field says which
parts were read, because "read the paper" usually means "read the method section and skimmed the tables."

*What exactly do we claim?* is answered by the **claims ledger**, `refs/claims.yaml`. A claim is one checkable sentence, such
as the tokenizer size the NCM authors used for TinyStories, tied to the source and page it came from. A claim marked
`spot-checked` has been compared against the primary text, and the linter refuses that label unless one of its sources was
read at `PDF-READ` or `CODE-READ` level. A claim about our own results can only be `reproduced` if it lists the runs that
back it. Until then it is `pending-run`, which is an honest way of saying "we intend to find out."

*What exactly was run?* is answered by **run records**, one JSON line per run in `runs/runs.jsonl`: the configuration, a
hash of it, the git commit and whether the working tree was dirty, the environment (including which GPU Colab gave you),
the seed, the metrics, the cost, and the claims the run supports. The run's name ends with the configuration hash, so a
changed setting can never be mistaken for the run you thought you were resuming. Failed runs and runs that never reached
their target get records too, because a result that hides its failures is a worse result.

## Try it

From the repository root, after creating the environment from the README:

```sh
.venv/bin/python -m ncmlab.cli refs report
```

You should see a count of sources and claims and a breakdown by status, with most of the literature still `UNVERIFIED` and
the NCM paper, the NCM code and the minimind code at the strong levels. Now break something on purpose. Open
`refs/claims.yaml`, change the status of `C-OURS-001` (our own parity result, which we have not run) from `pending-run` to
`reproduced`, and run

```sh
.venv/bin/python -m ncmlab.cli check
```

You should see `ERROR claim C-OURS-001: our-result marked reproduced but lists no runs` (followed by a second error saying a
result with no runs must stay `pending-run`) and a non-zero exit. Put the status back. Then open `docs/notes/ncm-paper.md`, add a citation to a source that does not exist, `[@made-up]`, and run `check`
again to watch the linter reject the dangling reference.

One limit is worth sitting with. The linter enforces the rule behind a label, never the truth behind it. Claim `C-NCM-003`
is marked `source-stated` rather than `spot-checked` because its equation was recovered from scrambled text extraction and
nobody has yet compared it with the rendered page; if you edited the label to `spot-checked`, the linter would accept it,
because the paper itself is `PDF-READ`. Only the habit of checking keeps that label honest, which is why the claim carries a
note saying what is still to do.

## What you should observe

The report counts match the files. `check` exits cleanly on the repository as shipped and fails on your two deliberate
breakages, for different reasons: one is a rule about missing evidence for our own result, the other about a dangling
reference. Running
`refs build` regenerates `refs/llms.txt`, a plain-text index of the project that an AI assistant can read at the start of
a session, and `refs/refs.bib`, which will become the bibliography of the paper.

## Exercises

1. Pick one `UNVERIFIED` source, read it, and upgrade its entry honestly: set `status`, write what you read in `coverage`, and
   add a claim that depends on it. Does the linter agree?
2. Write a one-line training script that calls `ncmlab.runs.new_run` and `finish`, appends a record, and run `runs lint`.
   Change one hyperparameter and confirm the run id changes; change `log_every` and confirm it does not.
3. Why does the ledger have a status `pending-run` instead of simply leaving out claims we have not tested yet?
