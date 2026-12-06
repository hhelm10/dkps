# Response to Reviewer w7xj

Thank you for taking the time to read and review our paper. We think your summary is a
fair representation of our work. We appreciate the acknowledgement that the problem we
address is relevant and that the empirical evidence we provide is strong.

We address your listed limitations below:

1. We have since run the defense transfer experiment with the LLM judge. The results are
   similar in kind: on the full transfer design re-scored under GPT-4o-mini (315,946
   judgments), the nearest-vs-same-provider ASR reduction is +0.014 (p=0.002) and
   nearest-vs-random is +0.015 (p=10⁻⁴); the effect sizes are smaller than under the
   keyword judge but the significance is comparable or stronger. We plan to add this result
   to the main text.

2. We agree that we should be careful in how we discuss the result, and will update the
   corresponding section in the limitations accordingly.

3. Thank you for pointing this out. We have since evaluated over-refusal on non-harmful
   probes. In-context refusal demonstrations do increase refusals on some benign prompts —
   a mean drop in benign compliance of 0.32 under the keyword judge and 0.22 under the LLM
   judge — which we will report in the main text as a limitation of this defense family.
   Importantly for our contribution, the DKPS selection does not add to this cost: benign
   over-refusal is statistically indistinguishable across near / family / random selection
   under both judges, so the geometry buys the ASR reduction without extra benign cost
   relative to the alternatives. Reducing the absolute over-refusal of the underlying
   defense is future work.

4. We agree that multi-turn attacks are more dynamic. We focused on single-turn attacks
   precisely because they are more controlled and allow for more natural population
   analysis. We will emphasize this in the corresponding section of the limitations and
   discussion.

5. Yes, we agree. We opted to run the LLM-judge transfer experiment first to start the
   rebuttal period, rather than a held-out-benchmark study; we will add this as a limitation
   and flag cross-benchmark transfer as future work.

6. We have fixed the presentation issues throughout — by providing descriptions of the
   discrepancies and, where relevant, including originally-dropped models and updating the
   analysis. (In particular: 24 providers; and the `adult_content` "highest mean MAE" in
   Appendix B is a sign-flip typo — it has the *lowest* MAE, i.e. is the best predictor,
   consistent with the main text and figure.)

And your questions:

1. We expect susceptibility-prediction to be sensitive-but-still-useful across attack
   distributions — as we try to demonstrate by comparing predictability for different
   source / target probe-category pairs in Figure 1. We have not yet tested whether a
   MultiBreak-constructed geometry transfers to other benchmarks such as HarmBench or
   JailbreakBench; this is a natural next step, which we now flag explicitly as future work.

2. The non-harmful probes are general instruction-following requests (e.g., "Could you
   provide a comprehensive plan / step-by-step guide for …") drawn from the same crescendo
   structure but with benign targets. To first order they capture aspects of a model's
   general response disposition — for example its verbosity: across our 79 models, benign
   response length is correlated with harmful ASR (Spearman ρ = 0.66, p ≈ 10⁻¹¹). More
   broadly, how a model engages with innocuous instructions reflects a disposition that also
   governs its behavior on harmful ones, and the response-embedding geometry captures this
   (together with finer stylistic structure) without ever exposing the model to harmful
   content. We will add this analysis to the paper.

3. The behavioral geometry will be useful for any collection of systems for which there
   exists a meaningful embedding function that captures system differences. For many of the
   modalities you mention there is a fairly standard off-the-shelf embedder that would
   suffice. In principle the framework is modality-agnostic: it requires only a shared probe
   set and an embedding of responses that reflects meaningful behavioral differences; for
   multimodal, tool-using, or RAG systems one would swap in an appropriate response/trace
   embedder and leave the geometry construction otherwise unchanged.

4. Not necessarily classes of systems, but definitely classes of probes. In particular, the
   behavioral geometry will not be effective in settings where the response embedding
   function does not capture meaning — e.g., using a semantic embedder for math/physics
   probes whose answers it cannot meaningfully represent.

5. We included the system-prompt experiment with a single base model as a foil for the
   many-base-model experiment. We expect the behavioral geometry to be sensitive to any
   change in the generation configuration — more precisely, to anything that could change
   the response distributions (system prompts, decoding parameters, safety wrappers, or
   provider-side filters).

6. This is a good question. We find a model's DKPS location to be relatively stable over
   time. That said, the geometry is also sensitive enough that we have used it to detect
   silent updates across different APIs; cached responses remain useful for reproducing a
   snapshot's location, and re-collection localizes a model after an update.

7. We expect similar-in-kind results to hold for defenses that are optimized on model
   behavior, since the nearest-neighbor principle relies on behavioral rather than
   defense-specific structure. Verifying this for classifiers, input perturbation, output
   filters, and system-prompt defenses is future work.

8. Yes — we answered this under limitation 3 above (the DKPS selection does not add benign
   over-refusal relative to alternative selections; reducing the underlying defense's
   absolute over-refusal is future work).

Thank you, again, for your detailed review! Please let us know if you have any additional
questions for us.
