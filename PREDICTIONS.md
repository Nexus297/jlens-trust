# Predictions, written before the bigger models were run

Written by Claude, the AI assistant used in this project, on 30 December 2026. First version about 5:10 pm IST, final version about 6:15 pm IST. Only GPT-2 small had results by then. (Qwen2.5-1.5B had two runs that were stopped before any score, an early small test in which the lenses were read wrongly, and one run that crashed before any score.)

**What changed at 6:15 pm:** GPT-2 showed that a lens fitted on real removals alone does at least as well as a J-lens corrected with removals, and that it has to be fitted on mixed text. So "our lens" is now the removal lens, fitted on 20,000 pieces of five kinds of text.

**Models still to run:** Qwen2.5-1.5B-Instruct, Qwen3-4B, Llama 3.1 8B, each at five depths.

**Main measure:** a lens names ten words. How many are among the 5% most pushed up when the thought is really taken away? Chance is 5%. "Later" means the 15 words after the next one. Scores are averaged over seven kinds of text.

1. Later words: the removal lens beats the J-lens at most depths in all three models, by 5 points or more on average in the two Qwen models. In Llama the gain is smaller or missing, because 20,000 removals are few for a state of 4,096 numbers.
2. In Qwen2.5-1.5B it also beats the R-lens and the J++ lens at every depth.
3. On the three kinds of text it was never fitted on, the gain is smaller but still above zero in Qwen2.5-1.5B.
4. Next word: the removal lens beats the logit lens at every depth but the last one or two.
5. The stand-out score (how far the ten words stand out from the rest) sorts J-lens readings: the top third beats the bottom third by 10 points or more at most depths in all three models.
6. Steps the model never writes down: the J-lens shows them in its top ten at least as often as the removal lens does.
7. In Llama, for sums like (13 + 8) * 2, the J-lens shows the middle result in its top ten for more than half of the sums the model gets right.

## Added at about 8:00 pm IST, after the Qwen2.5-1.5B scores

Prediction 5 failed in Qwen2.5-1.5B: the stand-out score only sorts readings in GPT-2. A second look at GPT-2 turned up another free sign: **agreement**, meaning how well the J-lens and the removal lens agree at the same spot. It has only been tried on GPT-2 so far.

8. Agreement sorts J-lens readings in Qwen2.5-1.5B, Llama 3.1 8B and Qwen3-4B too: rank correlation 0.25 or more with the share of right words at most depths in each.

## Added at about 8:45 pm IST, after two more checks on GPT-2

GPT-2 showed that the removal lens carries over from removing a thought to swapping it with another text's thought, but not to making it twice as strong or a fifth weaker. The bigger models had not been tested on this yet.

9. Swapped thoughts: the removal lens names more right words than the J-lens at most depths in Qwen2.5-1.5B, Qwen3-4B and Llama 3.1 8B, with a smaller gain than for removals.
10. Doubled or slightly weakened thoughts: in the first half of each model, both lenses get fewer right words than for removals, and neither is ahead by more than 5 points.
11. The gain is about each thought and not about words that most thoughts push up: after the general habit is taken away, at least half of the gain is left at most depths in each model.

## Added at about 9:15 pm IST, after one more check on GPT-2

In the first readings from Qwen3-4B, the removal lens often names commas and dashes. In GPT-2 its gain hardly shrinks when only ordinary words count (four letters or more, without the 100 most common ones). The bigger models had not been tested on this yet.

12. Ordinary words only: the removal lens still beats the J-lens at most depths in each of the three bigger models, with a smaller gain than for all words.

## Added on 31 December 2026 at about 9:05 pm IST, before steps 11 to 13

Tejas asked whether an idea can sit in several words at once, so that taking out one of them shows too little. That is a doubt about the answer key itself. Before writing this, only two sentences had been looked at, both in GPT-2. In "... when I heard a loud noise, and I saw ...", blanking "heard", "loud" and "noise" together did about three times as much to "screaming" as the three did one by one. And late in the model, some of the words the J-lens names ("Paris", "hear", "sound") were pushed down and not up. No averages over many texts existed.

Words used below. *Look-alikes*: the other words whose thoughts look most like the one in the slot. *Control*: as many other words that don't look like it. *Pushed down*: among the 5% whose scores fall most because of the thought (chance: 5%).

13. **Backups exist.** In GPT-2, a thought's own effect on later words is bigger once 4 look-alikes are blanked than once 4 other words are blanked, at the first three depths.
14. **They hide right words of the J-lens.** With the 4 look-alikes gone, the J-lens gets at least 2 points more right words than in the control, at most depths in GPT-2.
15. **The main result survives, but smaller.** With the 4 look-alikes gone, the removal lens still beats the J-lens at all five depths in GPT-2, by less than when the thought is removed alone.
16. **Single concepts.** In GPT-2, when only the strongest feature of a sparse autoencoder is taken out of the slot, both lenses get fewer right words than for the whole thought, and the removal lens is still ahead at the first three depths.
17. **Concepts are shared.** That feature is also active in at least one of the 23 words around the slot in more than half of the texts. In those texts, taking it out everywhere does at least 1.5 times as much as taking it out of the slot only.
18. **Wrong words are not random misses.** After block 10 in GPT-2, at least 20% of the J-lens's wrong words are pushed down.
19. **A known circuit is behind it.** GPT-2 has two heads that are known to push down words that already appeared (heads 10.7 and 11.10, counting from 0). With only these two kept from reacting to the removal, the J-lens names at least a third fewer pushed-down words after block 10, and no other pair of single heads from these two blocks does as much.

## Added on 31 December 2026 at about 9:34 pm IST, after a first round of step 11 on GPT-2

The first round (700 texts, GPT-2 only) showed that the J-lens does gain once the look-alikes are gone, by 5 to 7 points at the first four depths, and that the removal lens gains less. It also showed that hardly any of the J-lens's words are pushed down on average, so prediction 18 is about to fail and the circuit in prediction 19 has little to explain. The two sentences behind those two predictions were not typical.

A better question about circuits is **how** the look-alikes cover for a removed word. Later words read earlier ones through attention, and attention is shared out: what one word loses, others gain. So the look-alikes may simply be read more once the word is gone. The test: remove the word as before, but keep every attention pattern as it was in the untouched run (step 14).

20. **Attention is not the main reason.** In GPT-2, with the attention patterns kept, the J-lens gains less than half of what it gains from removing 4 look-alikes, on average over the first four depths.
21. **Bigger models.** In Qwen2.5-1.5B, Qwen3-4B and Llama 3.1 8B (as far as there is time to run them) the J-lens also gains at least 2 points from removing 4 look-alikes, compared with the control, at most depths. The removal lens's lead gets smaller at most depths, but stays above zero at most depths.

## Added on 31 December 2026 at about 9:41 pm IST, before step 15

First rounds of steps 11 and 12 on GPT-2 (700 texts) are in. With the look-alikes gone, and also for single concepts, the removal lens's early lead mostly disappears. But the removal lens learned from removals with everything else left in place, so it was never shown what a thought does once its backups are gone. Step 15 fits a second lens on exactly that, the *fair lens*: 20,000 texts, 4 look-alikes blanked first, then the thought.

22. **A better reading of the same state exists, also by the fairer key.** In GPT-2, with the look-alikes gone, the fair lens gets more right words than the J-lens at all five depths.
23. **It also reads single concepts better.** Although it never saw a single concept being removed, the fair lens gets more right words than the J-lens for single concepts at three or more of the five depths in GPT-2.

## Added on 31 December 2026 at about 10:25 pm IST, after steps 11 to 16 on GPT-2 and step 11 on Qwen2.5-1.5B

Where the earlier ones stand: 13, 14, 22 and 23 held, 13 only just at the first depth (1.02 times). 15, 16, 17, 18, 19 and 20 failed, at least in part. In Qwen2.5-1.5B, removing the look-alikes even puts the J-lens ahead of the removal lens at the first three depths. In GPT-2 the fair lens beats the J-lens by every key tried so far, also after the general habit is taken away.

24. **Swaps.** In GPT-2, when the state is swapped for another text's state and nothing else is touched, the fair lens beats the J-lens at all five depths, although it was fitted on something else.
25. **Bigger model, fair lens.** In the bigger model that gets a fair lens (Qwen2.5-1.5B if time is short), the fair lens beats the J-lens by the fairer key at all five depths, and beats the old removal lens at the first three.
26. **Bigger models, attention.** With attention patterns kept as they were, the J-lens gains at least 3 points at most depths in each bigger model that is tested.

## Added on 31 December 2026 at about 11:01 pm IST, before any new number from Qwen3-4B or Llama 3.1 8B

Two things came up. First, the two bigger models had been run with bfloat16 numbers to save space. In Qwen2.5-1.5B, a check on 8 texts showed that these are too coarse late in the model: the measured effect of a removal matched the exact one with 0.99, 0.96, 0.88, 0.77 and 0.76 at the five depths. The other 16-bit kind (float16) stayed at 0.99 or more. So the new tests on Qwen3-4B and Llama 3.1 8B use float16, and step 17 checks how much the old results of these two models suffered. Second, float16 is also about 8 times faster on the small GPU used tonight, so Llama 3.1 8B can take part after all.

27. **Rounding.** In Qwen3-4B, with exact numbers, both lenses get more right words than with bfloat16 at the last two depths, and the removal lens is still ahead at all five depths in the main test.

## Added on 1 January 2027 at about 12:25 am IST, while a fair lens for Qwen3-4B was being fitted and before any of its scores

28. **A third fair lens.** In Qwen3-4B, a fair lens fitted on 10,000 fairer removals (half as many as before) beats the J-lens by the fairer key at all five depths, and beats the old removal lens at the first four. At most depths it does not beat naming similar words without a lens.

## Where predictions 13 to 28 ended up, written on 1 January 2027 at about 12:40 am IST

| | Outcome |
|---|---|
| 13, 14 | Held in GPT-2, 13 only just at the first depth |
| 15 | Failed after block 2, held at the other four depths |
| 16 | Partly. Both lenses get fewer right words for single concepts, but the removal lens is only clearly ahead at the third depth |
| 17 | Failed: 24% to 41% of the texts instead of more than half, and 1.3 to 1.8 times instead of 1.5 or more |
| 18, 19 | Failed. Hardly any wrong words are pushed down, so the known circuit has little to explain |
| 20 | Failed. In GPT-2, attention is the main way other words cover |
| 21 | Partly. The J-lens gains at most depths in all three bigger models and the lead shrinks, but it stays above zero at most depths only in Qwen3-4B |
| 22, 23, 24 | Held |
| 25 | Held in Qwen2.5-1.5B |
| 26 | Held in Qwen2.5-1.5B and Llama 3.1 8B, failed in Qwen3-4B |
| 27 | Partly. The removal lens stays ahead at all five depths, but exact numbers hardly change the scores: by 1.6 points at most |
| 28 | Failed. The fair lens is ahead of the J-lens at the first two depths only, and level at the other three. It beats the old removal lens at three of the first four. It never beats naming similar words, as expected |

So 6 of the 16 held, 4 held in part and 6 failed. Most guesses about *why* were wrong.
