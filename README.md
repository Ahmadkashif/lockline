# Lockline

Answers a solo locksmith's line fast, so a locked-out caller doesn't dial the next listing.

P16 of the voice AI study track: **Bare-metal Voice Agent**. Private repo.

**Customer:** Solo mobile locksmiths.

**Their pain:** "Every call I miss with my hands in a door goes to a fake-local call-centre network."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p16_agent demo
./vl -m pytest p16_agent -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p16.html`
- `CLAUDE.md`: the rules the building agent follows.
