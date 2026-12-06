# Follow-up response to Reviewer w7xj

Thank you for reading and responding to our rebuttal. We do want to note a few things
related to cross-task transfer and over-refusal.

MultiBreak contains multi-turn attacks based on more than 2,500 unique intents. Included
in the 2,500 unique intents are 154 unique intents (of a possible 155) from HarmBench and
42 (of a possible 43) from JailbreakBench. As such, we think the most appropriate "cross
task" analysis is actually the cross-category analysis we already include in the paper.

We have also since measured over-refusal much more extensively across the defense-transfer
design, with benign compliance measured before and after each transferred defense. We
highlight two findings:

(1) The over-refusal is intrinsic to the defense mechanism. The mean transferred
over-refusal is 0.31, the median defense in the pool averages 0.31, and even the
lowest-cost defense in the 220-candidate pool averages 0.21. We will report these
measurements in the revision in the added over-refusal discussion / limitation.

(2) Geometry-based transfer does not incur a larger over-refusal cost compared to other
transfer methods under either judge. The nearest-selected defense's over-refusal is
statistically indistinguishable from same-provider transfer (Wilcoxon signed-rank
$p=0.12$ keyword; $p=0.46$ LLM) and from random-dev transfer ($p=0.12$ keyword;
$p=0.97$ LLM). We will also report these measurements in the over-refusal discussion /
limitation.

We hope that this additional information better addresses 2 of your remaining 3 issues —
thank you, again, for your time!
