# Precision

Each model has one page for what it computes in and what each rounding costs. The method is shared: the
[quality suite](quality-suite.md).

- [Qwen3.8-Flash-Next](qwen38-flash-next.md): stages, prefill, the measured costs, drafting and the lossy flags.
- [Mistral 5 Nano](../models/mistral5.md#quality): its scores against the release. What its pack rounds: [model
  file](../model-file.md#mistral-5-pack).
- [How quality is measured](quality.md): the suite in brief, the lossy routing flags, greedy identity and wikitext KLD
  (its BF16 bases and reproduction commands).
- [Quality suite](quality-suite.md): the quality measure. A stored BF16 reference on chat conversations, scored by KLD, top-1
  and PPL ratio with conversation-bootstrap error bars, paired A/B and a smoke slice.
