# Swaps while decoding

The Qwen4 family. VRAM holds some of the experts, and which ones matter changes with the conversation. After every window a round
exchanges a few: the experts used most lately that have no slot come in, and those used least go out.

| Setting | Default | Meaning |
| --- | --- | --- |
| `adapt-swaps` | 8 | The most experts a round exchanges. When far more would be worth it, as after a change of subject, the next round may do four times as many. |
| `adapt-every` | 1 | Windows between two rounds. |
| `adapt-decay` | 0.85 | What a round leaves of the counts. Lower forgets sooner. |

- **Cost:** a swap copies an expert to the card, and the one that leaves goes back to the RAM copy. The copies run beside the windows.
- **When it helps:** most where the RAM copy holds nearly every expert, as with Qwen4 A3B. An expert that has to come from the SSD
  first is not worth a swap for one use.
- **When to turn it off:** `"adapt-swaps": 0` keeps the start's placement, and so does the same text for the same request. The RAM
  copy still follows the conversation between requests where the application cache is on.
- **Repeatability:** rounds go by windows, not by the clock. The same requests in the same order give the same placement. A
  different history gives another one, and an expert's last bits depend on where it is computed
  ([what changes a reply](../precision/index.md#what-changes-a-reply)).

`expert-profile-save` writes what a run learned, and the next start places from it.

The `hit=` of a request's log line is the share of expert lookups that VRAM served. More is not always faster, since a round
costs copies: compare the `tok/s`.
