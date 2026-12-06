# Response to Reviewer ZewN

Thank you for taking the time to review our submission. We think your summary is a fair
representation of our work and we appreciate you acknowledging the importance of
per-configuration safety. We address your weaknesses below:

> Measurement-validity concern

We acknowledge that there is a difference between a multi-turn attack and using the last
turn of the attack as a single-turn attack. However, we measure ASR on this single-turn
attack throughout and do not compare the reported ASR to the multi-turn ASR. As such, our
measurements are internally consistent and valid.

(It is possible that we misunderstood your point here — please let us know if that is the
case!)

> Defense transfer with LLM-as-a-judge

We have since run the cross-model defense transfer experiment with the LLM judge. The size
of the improvement in ASR reduction is smaller (likely due to the fact that ASR for LLM as
a judge is smaller in general), though the result is more statistically significant: for
nearest-versus-random the gain is +1.5% (Wilcoxon p < 10⁻³), and for nearest-versus-family
the gain is +1.4% (Wilcoxon p = 0.002). We will include this result in the main text.

> Internal inconsistencies

Thank you for catching these inconsistencies. The majority of them are due to us
under-describing our data and model filtering process. Specifically:

- The correct number of model providers we studied is 24.
- The raw number of categories in the taxonomy of the attacks is 19. Some categories had
  too few attacks, and so we dropped 2 (espionage and tax evasion) and merged 5 into
  semantic parents, yielding a final 12 categories.
- There were 2,666 total attacks from the 19 categories. After dropping espionage and tax
  evasion there were 2,622 remaining.
- The "39,440" was due to a model/probe count transcription error (39,440 = 493 × 80). We
  now report the correct count for the 82 models we consider.
- We have updated the text's "m=2" to match Figure 2's caption of "m=5".
- We applied each development model's optimized defense to 30 target models, and the win
  tally is over those 30 (21 of 30, i.e. 70%, one-sided binomial p = 0.021). The "out of
  44" was a typo; the correct denominator is 30, which we have made consistent throughout.

> Reproducibility

We acknowledge the limitation of some model snapshots not being available in the future.
This is, unfortunately, true when studying real black-box models from a real API service.
As for the reproducibility of the experiments, we plan to publicly release all
data-processing scripts and the code to reproduce all figures upon acceptance.

Thank you again for taking the time to review our submission — please let us know if you
have any remaining questions for us!
