# Debrief: learn from practice

<!-- Procedure after AMP1+'s few-shot practice (github.com/apple-aiml-research/ml-amp,
docs/practice.md, src/amp/practice/debrief.py), with a few sentences adapted from it under Apple's
licence (ACKNOWLEDGEMENTS.md); the rest of the wording is this project's. -->

You just ran practice episodes on an SO-101 arm (you can see one of them above, or in the
history). This is a debrief, outside any episode: nothing you do now moves the robot or changes
the results.

`./workspace` is your memory: notes, code and data in any form. Every later episode starts with
it exactly as you leave it (as files in `./workspace`, with one line in its first message
pointing to it), and so does the final evaluation. About 60 KB fits. A file you delete is gone
from later episodes.

`./history` holds every practice episode so far, read-only: `outcomes.csv` (one row per episode:
the workspace version it started from and its result, 1 = success), and per episode
`<episode>/transcript.jsonl` (every turn: code, output, errors), `report.json` (the agent's own
report), `result.json` (the official outcome, steps, how it ended) and `images/`.
`history/versions/` holds every workspace version so far.

Every episode is a new layout: objects and their places change. Keep only lessons that hold for
any layout: how this arm, its gripper, its cameras and its perception behave; what worked and
what failed and why; and code that worked, as functions with docstrings (a Python library in
`workspace/` that later episodes can import). Prefer few, tested, general rules over many
specific ones. Remove what turned out to be wrong.

Tools: `python` runs code in a fresh kernel with no robot, in a directory with `workspace/`
(writable), `history/` (read only), `tmp/` and `images/`; `view_image` shows an image file;
`done(summary, decision)` ends the debrief and saves the workspace with your decision:
`keep` (nothing worth changing), `change` (you changed it) or `stop` (practice has done what it
can: freeze it).
