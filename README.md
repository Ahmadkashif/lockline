# Lockline

Answers a solo locksmith's line fast, so a locked-out caller doesn't dial the next listing.

P16 of a 20-build voice AI portfolio: **Bare-metal Voice Agent**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Solo mobile locksmiths.

**The problem, in their words** (paraphrased from research notes): "Every call I miss with my hands in a door goes to a fake-local call-centre network."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p16_agent demo
./vl -m pytest p16_agent -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p16.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
