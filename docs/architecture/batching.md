# Batch slots

How several conversations share one card (`--parallel N` on the server, `--batch N` on the engine). The Qwen4 family takes up to
8 slots, Mistral 5 Nano one.

## Replies take turns

The replies under way take the card in turn, whole windows at a time. The waiting ones keep their conversation in RAM.

- **A turn** lasts between 250 ms and 1 s: as long as it takes for the change to be a twentieth of it (`calc/turns.hpp`). A client sees
  its reply move several times a second or once every few seconds, depending on how many slots are busy.
- **A change** saves the conversation that leaves the card and brings in the next one. A saved copy stays, so the next save only
  adds the rows written since.
- **A new prompt** is read whole while the replies wait. When a prompt less than half as long arrives meanwhile, the longer
  read stops at its next checkpoint, the short one goes first, and the long one goes on from there. A read gives way twice at most.
- **RAM:** each waiting conversation takes its caches' size in page-locked RAM. A request for which there is no room is refused.

A lone request runs as it would without slots.

## Why not one pass for all

A window with rows of several conversations would share the fixed cost of a pass, and that pays where the experts are on the
card. Here most are not. Rows of different conversations choose different experts: with 10 of 512 a row, one row touches 10 of a
layer's experts, two rows 20, four rows 39, eight rows 75. Each of them beyond the card costs a CPU product or a read
from the SSD, so a shared window costs almost as much as its parts in turn. Drafts of one conversation overlap much more, so the rows of a
window are better spent on them.

Turns also keep each reply independent of the others: a window never holds another conversation's rows.

## Checks

`turn_is_over`, the slot commands and the reports are calculations with tests in `serving_test`; saving and restoring rows has
`parking_test`. `tools/batch_identity.py ENGINE --model PACK --slots 2,4` runs prompts alone and then together and compares the
tokens.

## The older engine

`bin/basalt` runs the rows of all slots in one pass. Its window is a list of segments, one a conversation: consecutive rows
with that conversation's positions, caches and running state (`model/batch_window.hpp`, `kernels/window_segs.hpp`). A row's result
may not depend on the other rows of its window, which `--diag-batch-check` verifies (`model/batch_check.hpp`). The model's session
derives from `model::BatchSession` (`model/batch_driver.hpp`), and `src/program/serve/batch_round.cpp` schedules the rounds.
