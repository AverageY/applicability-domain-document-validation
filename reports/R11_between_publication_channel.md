# R11: The between-publication channel of the AD signal

The mean AUC of E7's document-block permutation null. The permutation shuffles error labels within each publication and preserves which compounds belong to which publication, so this level is the AD skill carried by between-publication structure alone. 39 paired targets, LightGBM; paired differences bootstrapped over targets (10,000 draws, seed 42).

| condition | between-publication channel | observed AD | channel margin over chance |
|---|---|---|---|
| A: publications seen (conventional) | 0.624 | 0.664 | +0.124 |
| B: publications withheld | 0.555 | 0.568 | +0.055 |
| C: future publications | 0.491 | 0.494 | -0.009 |

The channel collapses alongside the AD itself:

| contrast | between-publication channel | observed AD |
|---|---|---|
| A → B | +0.069 [+0.033, +0.107] | +0.096 [+0.053, +0.139] |
| A → C | +0.133 [+0.099, +0.169] | +0.169 [+0.130, +0.211] |

Of the observed A→B drop of 0.096, the between-publication channel accounts for 0.069 (72%).

**Verdict: CHANNEL-COLLAPSES — the between-publication component of the AD signal falls from 0.624 to 0.555 to 0.491 across the three conditions (paired A→B +0.069 [+0.033, +0.107]). Holding out publications removes the between-publication signal itself, not merely the within-publication one — an independent corroboration of section 3.4 from a different construction.**

Pre-set reading: the between-publication channel corroborates section 3.4 if its A→B decline is positive with a 95% interval excluding zero; it would contradict section 3.4 if the channel held up (interval containing zero or negative) while the observed AD fell.
