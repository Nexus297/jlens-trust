# When can you trust the J-lens?

A lens turns a language model's inner state at one word into a list of words. The [Jacobian lens](https://transformer-circuits.pub/2026/workspace/) (J-lens) does this with slopes: if the state changed a tiny bit, which words would become more likely, on average?

This project checks those lists against what really happens when the state is taken out of the model. It also fits a second lens to 20,000 real removals, the **removal lens**, to see how much better a lens of the same kind can do.

## The short answer

| You want to know | Trust the J-lens? | What the tests show |
|---|---|---|
| The very next word, read late in the model | **Yes** | 92% to 98% of its ten words are right at the last depth tested |
| A step the model works through but never writes down | **Often** | in its top ten for 37 of 41 two-step questions and all 22 sums in Llama 3.1 8B, but only 6 of 13 and 12 of 30 questions in the Qwen models |
| What a state does to the next 15 words, read early | **No** | at the first depth tested, 13% to 31% of its words are right, about as many as when you just name words similar to the one on the page |
| What turning a thought up or down does | **No** | at the first three depths 8% to 26% of its words are right, and the removal lens is hardly better (7% to 30%) |
| Whether one single reading is a good one | **No free sign** | two signs worked in GPT-2 and failed in the three bigger models. If a reading matters, run the model once more without the thought |

![How many of the ten named words were right, in four models](figures/right_words.png)

When a thought is taken out, the removal lens names more right words than the J-lens at all 20 depths in four models. Two things weaken that result:

- **Other words can cover for the removed one.** With the most similar words blanked first, the removal lens is clearly ahead at only 10 of 20 depths. A new lens fitted on this fairer kind of removal, the *fair lens*, is ahead at all 10 depths in GPT-2 and Qwen2.5 1.5B, but only at the first two in Qwen3 4B. [More on this below](#when-other-words-cover-for-the-removed-one)
- **Part of the lead is general knowledge** of what any removal does. The removal lens is also much worse at showing hidden steps.

**So the two lenses answer different questions.** The J-lens shows what the model is working with. The removal lens tells better what happens in this text when the thought is taken out, and that includes how other words step in for it.

## The test

1. Pick one word in a text (the *slot*) and one depth in the model.
2. Run the text as it is. Run it again with the average state in the slot (the *blank*). The state minus the blank is the *thought*, and the difference between the two runs is what the thought really did.
3. Ask each lens for the ten words it thinks the thought pushes up.
4. A named word is **right** if it is among the 5% most pushed up in reality. Guessing gives 5%.

The slot is word 17 of a 32-word piece. ("Word" here means a token: most are whole words, some are parts of words, commas or blank lines.) *Later* means the 15 words after the next one, and *now* means the very next word. Lenses are fitted on Wikipedia, children's stories, news, code and film reviews. They are scored on fresh texts of four of those kinds and on three kinds never used for fitting: chats, maths questions and government reports.

## Results

Right words out of ten for the *later* words, average of seven kinds of text. The last row for each model is the lead on the three kinds of text the removal lens never saw, with a 95% interval.

| | early | | middle | | late |
|---|---|---|---|---|---|
| **GPT-2 small**, after block | **2** | **4** | **6** | **8** | **10** |
| No lens: words similar to the word itself | 29% | 37% | 43% | 46% | 45% |
| J-lens | 31% | 41% | 53% | 65% | 72% |
| J-lens built on our texts, aimed at the same words | 31% | 41% | 53% | 67% | 80% |
| Removal lens | 47% | 55% | 63% | 72% | 84% |
| Lead over the J-lens on unseen kinds, in points | +14 (12 to 16) | +12 (10 to 13) | +7 (5 to 8) | +4 (2 to 6) | +11 (9 to 13) |
| **Qwen2.5 1.5B**, after block | **6** | **11** | **16** | **21** | **25** |
| No lens: words similar to the word itself | 27% | 21% | 32% | 35% | 34% |
| J-lens | 23% | 21% | 35% | 36% | 13% |
| J-lens built on our texts, aimed at the same words | 25% | 21% | 33% | 39% | 37% |
| Removal lens | 46% | 27% | 40% | 44% | 28% |
| Lead over the J-lens on unseen kinds, in points | +15 (13 to 18) | +2 (1 to 4) | +1 (-1 to 3) | +6 (4 to 8) | +12 (10 to 14) |
| **Qwen3 4B**, after block | **8** | **13** | **19** | **25** | **31** |
| No lens: words similar to the word itself | 33% | 34% | 36% | 45% | 46% |
| J-lens | 29% | 27% | 38% | 59% | 73% |
| Removal lens | 48% | 48% | 51% | 76% | 81% |
| Lead over the J-lens on unseen kinds, in points | +16 (14 to 19) | +15 (13 to 17) | +11 (8 to 13) | +14 (12 to 16) | +4 (2 to 6) |
| **Llama 3.1 8B**, after block | **7** | **12** | **17** | **22** | **27** |
| No lens: words similar to the word itself | 13% | 24% | 29% | 28% | 26% |
| J-lens | 13% | 25% | 36% | 48% | 59% |
| Removal lens | 38% | 40% | 52% | 59% | 69% |
| Lead over the J-lens on unseen kinds, in points | +19 (17 to 21) | +9 (7 to 11) | +9 (7 to 11) | +6 (4 to 9) | +7 (4 to 9) |

**The very next word.** The J-lens gets 17% right at the first depth and 92% to 98% at the last. A removal lens aimed at the next word gets 65% to 75% at the first depth and 99% to 100% at the last.

**Another position, and the next 90 words.** With the slot at word 33 of 128, the removal lens leads by 0 to 34 points.

## Is it a fair comparison?

- **Same texts, same aim.** For GPT-2 and Qwen2.5 there is also a J-lens built from scratch on the same mix of texts and aimed at the same 15 words. It scores about like the published one until late in the model. The removal lens beats it at 9 of 10 depths. The exception is the last depth in Qwen2.5, where it also loses to the guess without a lens.
- **Read at its best.** The published lenses aim at the state before the model's last scaling step, so their guess has to go through that step. The reading of the blank is also subtracted, which helps the J-lens at 16 of 20 depths. At the other four the usual reading is up to 9 points better, and still behind the removal lens.
- **Not luck.** The brackets in the table are 95% intervals from drawing the test texts again 4,000 times. One of the 20 includes zero.
- **Not the cut-offs.** In GPT-2 and Llama, the removal lens stays ahead with 5, 10 or 25 named words, with "right" meaning the top 1%, 5% or 10%, and at every depth.
- **Not only commas.** The removal lens often names commas, blank lines and word fragments. Its lead stays when only ordinary words count: four letters or more, without the 100 most common ones.
- **Partly a general habit.** Taking out any thought has some effects in common, and the removal lens has learned them. Without them, about half of its lead or more is left in the first three models. In Llama it is 40% to 50%, and nothing after block 22.

| Lead of the removal lens, in points | early | | middle | | late |
|---|---|---|---|---|---|
| **GPT-2 small**: as it is | +17 | +14 | +10 | +9 | +12 |
| general habit taken away | +15 | +12 | +9 | +10 | +19 |
| ordinary words only | +13 | +10 | +9 | +6 | +10 |
| **Qwen2.5 1.5B**: as it is | +23 | +5 | +6 | +8 | +14 |
| general habit taken away | +12 | +6 | +9 | +8 | +31 |
| ordinary words only | +14 | +4 | +5 | +8 | +25 |
| **Qwen3 4B**: as it is | +18 | +21 | +14 | +18 | +6 |
| general habit taken away | +16 | +12 | +9 | +9 | +7 |
| ordinary words only | +15 | +12 | +7 | +10 | +8 |
| **Llama 3.1 8B**: as it is | +25 | +15 | +15 | +10 | +9 |
| general habit taken away | +10 | +7 | +7 | 0 | +4 |
| ordinary words only | +17 | +7 | +10 | +7 | +7 |

## When other words cover for the removed one

*Added on 31 December, after Tejas spotted this gap in the test.*

An idea can sit in more than one word. In "when I heard a loud noise", the idea of sound is in "heard", "loud" and "noise". Take out "heard" alone and little changes, because the other two still carry it. A lens that says "heard" is about sound then gets marked wrong.

So the test was repeated with a fairer answer key. First, the 4 words whose thoughts look most like the one in the slot are blanked. Then the thought is taken out as before, and only that last step counts. As a control, 4 other words are blanked instead. Effects are measured on words 9 to 23 after the slot, so that no blanked word is among them.

![How far the removal lens is ahead of the J-lens, by the usual and by the fairer key](figures/backup_words.png)

**What changed:**

- **The J-lens had been graded too harshly.** Once the look-alikes are gone, it gets 2 to 11 points more right words than in the control at 15 of 20 depths. It gains most in Llama 3.1 8B. In Qwen3 4B after block 8 it loses 7 points.
- **The removal lens's lead mostly shrinks.** By the usual key it is ahead at all 20 depths. By the fairer key it is clearly ahead at 10, too close to call at 3 and behind at 7. All 7 are among the first three depths of a model. At the last depth it stays 8 to 20 points ahead in all four.
- **Sometimes any blank will do.** In Qwen2.5 1.5B after block 6 and Llama 3.1 8B after block 7, blanking 4 unrelated words already takes away nearly all of the lead. There, it seems to come from how the model reacts to any blank at all. In Llama, freezing attention shrinks the effect of such a removal to a tenth.
- **A guess without a lens is hard to beat this far from the slot.** By the fairer key, naming words similar to the removed one does clearly better than the J-lens at 14 of 20 depths, and better than the removal lens at 13.

**Can a lens still do better?** The removal lens learned from removals in which other words could cover, so it never saw what a thought does without that cover. A second lens, the **fair lens**, was fitted on 20,000 fairer removals (10,000 in Qwen3 4B). A twin with the same texts and the usual removals shows what the fairer training adds.

Right words out of ten by the fairer key, average of seven kinds of text:

| | early | | middle | | late |
|---|---|---|---|---|---|
| **GPT-2 small**, after block | **2** | **4** | **6** | **8** | **10** |
| No lens: words similar to the word itself | 49% | 52% | 56% | 56% | 53% |
| J-lens | 43% | 52% | 61% | 64% | 63% |
| Removal lens | 41% | 54% | 64% | 73% | 82% |
| Twin: new texts, usual removals | 48% | 61% | 70% | 74% | 80% |
| Fair lens: same texts, fairer removals | 61% | 68% | 72% | 73% | 78% |
| Lead of the fair lens over the J-lens on unseen kinds, in points | +19 (17 to 20) | +13 (11 to 14) | +7 (6 to 8) | +7 (5 to 9) | +13 (11 to 15) |
| **Qwen2.5 1.5B**, after block | **6** | **11** | **16** | **21** | **25** |
| No lens: words similar to the word itself | 44% | 44% | 54% | 54% | 51% |
| J-lens | 25% | 31% | 42% | 24% | 15% |
| Removal lens | 17% | 18% | 35% | 39% | 29% |
| Twin: new texts, usual removals | 20% | 17% | 43% | 45% | 30% |
| Fair lens: same texts, fairer removals | 47% | 46% | 50% | 47% | 28% |
| Lead of the fair lens over the J-lens on unseen kinds, in points | +21 (19 to 24) | +13 (11 to 15) | +5 (3 to 7) | +20 (18 to 23) | +13 (11 to 15) |
| **Qwen3 4B**, after block | **8** | **13** | **19** | **25** | **31** |
| No lens: words similar to the word itself | 46% | 49% | 57% | 62% | 59% |
| J-lens | 22% | 31% | 42% | 50% | 51% |
| Removal lens | 25% | 30% | 37% | 55% | 62% |
| Twin: new texts, usual removals | 25% | 32% | 36% | 54% | 55% |
| Fair lens: same texts, fairer removals | 35% | 36% | 40% | 48% | 50% |
| Lead of the fair lens over the J-lens on unseen kinds, in points | +12 (8 to 15) | +1 (-3 to 5) | -9 (-13 to -5) | -10 (-15 to -6) | -9 (-13 to -4) |

- **In GPT-2 and Qwen2.5 1.5B the fair lens beats the J-lens at all 10 depths** by this key: by 9 to 18 points and by 8 to 23. In GPT-2 the lead stays without the general habit and with ordinary words only. The fair lens reads the same state with the same kind of table. So in these two models the J-lens does leave out things that are there, and this no longer rests on a key with a gap in it.
- **In Qwen3 4B it only works early.** It is 13 and 6 points ahead at the first two depths and level at the other three. On kinds of text it never saw, it falls 9 to 10 points behind there. It was fitted on 10,000 removals instead of 20,000, for states more than three times as long as GPT-2's. More removals might fix this, but that wasn't tried.
- In GPT-2 it also beats the J-lens when a thought is swapped for another text's thought (5 to 11 points) and when only one concept is taken out (1 to 11 points).
- It was fitted on words 9 to 23 after the slot. On the 15 nearer words of the main test in GPT-2, it is 4 to 9 points ahead up to block 6, 3 points behind after block 8 and level after block 10.
- **The catch:** naming words similar to the removed one, without any lens, beats every lens here from block 16 on in Qwen2.5 1.5B and at the first four depths in Qwen3 4B. One reason is that a word makes itself more likely later in the text. In GPT-2 the removed word is among the top 5% in about 80% of the texts from block 6 on.

**How do other words cover?** Mostly through attention, in three of the four models. Later words share out a fixed amount of attention, so when one word is blanked, the others get more of it. The [GIM paper](https://arxiv.org/abs/2505.17630) describes this effect. With all attention patterns frozen, the J-lens gets 4 to 12 points more right words in GPT-2, 2 to 15 in Qwen2.5 1.5B and 4 to 12 in Llama 3.1 8B. In Llama the removal lens's lead then all but disappears: between -4 and +4 points, instead of +13 to +27. Qwen3 4B is the exception. There, freezing attention changes the J-lens's score by 1 point or less at four of five depths, so something else must cover.

**Single concepts.** Taking out one concept, found with a [sparse autoencoder](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted), is a cleaner removal than taking out a whole word. In GPT-2 the removal lens is then level with the J-lens after blocks 2 and 4, and 2 to 9 points ahead later on. For the very next word, the usual list on a feature's page (which words its direction points at) does as well as the J-lens or better. For the 15 words after that, the J-lens gets 10 to 24 points more right words than that list.

## Does it hold for other changes?

The removal lens learned from one kind of change: the average state goes in. So it was tested on three others.

![Right words for four ways of changing the same thought](figures/other_changes.png)

- **Swapped with another text's thought:** the removal lens is ahead at 18 of 20 depths, usually by less than for removals. The J-lens is ahead at the first depth in Llama and the second in Qwen2.5.
- **Made twice as strong, or a fifth weaker:** at the first three depths both lenses are poor, with 7% to 30% right. At the last two, the removal lens is 6 to 36 points ahead.
- **The same thought in 24 other sentences:** the two lenses describe its effects about equally well in GPT-2. At the first three depths of the bigger models, the J-lens does it better. So the removal lens is about what a thought does *here*, and the J-lens more about what it does *in general*.

## Why the J-lens misses

The J-lens averages slopes over many texts, and each slope is measured with that text's own thought still in the slot. In GPT-2, what a small nudge does on top of another thought hardly agrees between two sentences: a match of 0.05 out of 1 after block 2, and 0.39 after block 10. A whole thought in an emptied slot is much steadier, at 0.25 and 0.74. An average can only keep what the sentences have in common, and early in the model that is very little. This was only measured in GPT-2. [neuron-lens](https://github.com/stdlogits/neuron-lens/blob/main/docs/findings/reading-neurons.md) found the same for single neurons in Qwen3 8B: before layer 21, one neuron's effects in two texts hardly agree.

![How steady a thought's effect is from sentence to sentence](figures/steadiness.png)

## Steps the model never writes down

Some questions need a step in between. For "The capital of the country where the city of Barcelona is located is", a model has to work out Spain before it can say Madrid. The table counts how often that hidden step was among a lens's ten words at one of the five depths. Only questions the model answered correctly count.

| | Answered right | J-lens | J++ lens | Removal lens |
|---|---|---|---|---|
| Qwen2.5 1.5B, questions | 13 | 6 | 4 | 0 |
| Qwen3 4B, questions | 30 | 12 | 21 | 0 |
| Llama 3.1 8B, questions | 41 | 37 | not tested | 12 |
| Llama 3.1 8B, sums like (13 + 8) * 2 | 22 | 22 | not tested | 4 |

As a control, another question's hidden step was never among the ten words, except for sums (3 of 22 for the J-lens).

This is the J-lens's strength, and the removal lens misses it. A hidden step doesn't have to change the next words much to be there.

## Which single readings to believe

Two signs cost nothing extra: how far the ten words stand out from the rest, and how well the two lenses agree. Both work in GPT-2. Halfway through the model, readings where the lenses agree most have 76% right words, against 34% where they agree least.

In the three bigger models neither sign is strong enough. The third where the lenses agree most is only 2 to 22 points better than the third where they agree least. A yes/no rule built on it beats "always give the commoner answer" by 4 points at most. For any single reading that matters, one more run without the thought settles it.

![Right words, sorted by how well the two lenses agree](figures/agreement.png)

## Predictions

[PREDICTIONS.md](PREDICTIONS.md) was written before the bigger models had results. Later checks got their own predictions first.

| | Prediction | Outcome |
|---|---|---|
| 1 | The removal lens beats the J-lens on later words, by less or not at all in Llama | Held, and Llama's gain is as big as the others |
| 2 | In Qwen2.5 it also beats the R-lens and the J++ lens at every depth | Held |
| 3 | On unseen kinds of text the gain in Qwen2.5 is smaller but above zero | Held, though one interval includes zero |
| 4 | On the next word it beats the logit lens, except at the last depths | Held, and it is ahead at the last depths too |
| 5 | The stand-out sign sorts readings in the bigger models | **Failed** in all three |
| 6 | The J-lens shows hidden steps at least as often | Held in all three |
| 7 | In Llama it shows the middle result of more than half of the sums | Held, 22 of 22 |
| 8 | The agreement sign sorts readings in the bigger models | **Failed** in all three |
| 9 | The lead carries over to swapped thoughts, but smaller | Held |
| 10 | For doubled or weakened thoughts, both lenses are poor in the first half, and within 5 points of each other | **Partly**: both are poor, but the removal lens is up to 9 points ahead in Qwen3 |
| 11 | At least half of the lead is left without the general habit | Held in both Qwen models, **failed** in Llama |
| 12 | The lead stays when only ordinary words count | Held in all three |
| 13 | In GPT-2, a thought does more on its own once its 4 look-alikes are blanked, at the first three depths | Held, by 2% to 17% |
| 14 | The J-lens then gets at least 2 points more right words at most depths in GPT-2 | Held, 5 to 7 points at four depths |
| 15 | The removal lens still beats the J-lens at all five depths in GPT-2, by less | **Failed** after block 2, held at the other four |
| 16 | For single concepts both lenses get fewer right words, and the removal lens is ahead at the first three depths | **Partly**: both get fewer, but it is only clearly ahead at the third |
| 17 | The concept is also in another nearby word in more than half of the texts, and taking it out everywhere does at least 1.5 times as much | **Failed**: 24% to 41% of the texts, and 1.3 to 1.8 times |
| 18 | After block 10 in GPT-2, at least 20% of the J-lens's wrong words are pushed down | **Failed**: about 1% |
| 19 | Two known heads that push down repeated words are behind that | **Failed**, as there was little to explain |
| 20 | In GPT-2, attention is not the main way other words cover | **Failed**: it is |
| 21 | In the bigger models the J-lens also gains 2 points or more at most depths, and the removal lens's lead shrinks but stays above zero at most depths | **Partly**: the J-lens gains in all three and the lead shrinks, but it stays above zero at most depths only in Qwen3 4B |
| 22 | In GPT-2 the fair lens beats the J-lens by the fairer key at all five depths | Held, by 9 to 18 points |
| 23 | It also beats it on single concepts at three or more depths | Held at all five, by 1 to 11 points |
| 24 | It also beats it on swapped thoughts at all five depths | Held, by 5 to 11 points |
| 25 | In Qwen2.5 1.5B the fair lens beats the J-lens by the fairer key at all five depths, and the removal lens at the first three | Held, by 8 to 23 points over the J-lens |
| 26 | With attention frozen, the J-lens gains 3 points or more at most depths in each bigger model | Held in Qwen2.5 1.5B and Llama 3.1 8B, **failed** in Qwen3 4B |
| 27 | In Qwen3 4B, full numbers raise both lenses' scores at the last two depths, and the removal lens stays ahead at all five | **Partly**: it stays ahead at all five, but the scores hardly move |
| 28 | In Qwen3 4B a fair lens beats the J-lens by the fairer key at all five depths and the old removal lens at the first four, but at most depths not a guess without a lens | **Failed**: ahead of the J-lens at the first two depths only. It never beats the guess |

## What went wrong on the way

- The first version skipped the model's last scaling step when reading the J-lens. That made the J-lens look 5 to 18 points worse than it is.
- The first explanation was that tiny nudges are the problem. A test showed that size hardly matters. What matters is whether another thought is already in the slot.
- The first removal lens was fitted on Wikipedia only. Its gain vanished on stories and code. Fitting on mixed text fixed that.
- Two signs for spotting good readings worked in GPT-2 and then failed in the bigger models.
- The first headline was "the removal lens is better". The later checks showed that this is only half of the story: part of its lead is a general habit, and it misses the hidden steps.
- The answer key itself had a gap. Other words can cover for the removed one, which made the J-lens look worse than it is, and part of the removal lens's lead came from that.
- The first explanation for the J-lens's wrong words was a known circuit that pushes down words that already appeared. It isn't: only about 1% of the wrong words are pushed down after block 10 in GPT-2.
- The two biggest models were run with rounded numbers (bfloat16) to save space, and this project measures small changes. In Qwen2.5 1.5B such rounding would have spoiled the key late in the model, but that model was run with full numbers. Repeating the main test on Qwen3 4B with full numbers moved no score by more than 2 points. In Llama 3.1 8B, a repeat with finer 16-bit numbers on 700 other texts came out up to 3 points higher for both lenses, in the same order.
- Several runs ran out of memory and were repeated after a fix.

## What this doesn't show

- One position in short pieces of text, and effects on the next 15 words. One extra test used another position and the next 90 words.
- The removal lens predicts what a thought does in its own sentence. That is not the same as showing everything the model has in mind.
- The removal lens is harder to read. In the bigger models, 35% to 58% of its words are whole words at all but one depth. The rest are commas, blank lines and word fragments. They really do change, but they tell a person little. For the J-lens it is 61% to 88% from the second depth on.
- At the middle depth of Qwen3 4B and at four of five depths in Llama 3.1 8B, no lens tested here beats the J-lens by the fairer key. A fair lens for Llama wasn't fitted.
- By the fairer key, only the J-lens and the lenses fitted here were compared. The logit lens, the tuned lens, the R-lens and the J++ lens were not, and could rank differently.
- Words that could cover are found by how similar their thoughts are, 4 per text. Ideas can be shared in ways this doesn't catch.
- "Right" depends on the 5% cut-off and on using only words that appear in the test texts. Other cut-offs gave the same order in the two models where they were tried.
- The lenses of the three bigger models were fitted once. In GPT-2, a second fit on the same texts gave the same numbers to within 0.1 points, and two fits on other texts stayed within 0.7 points.

## Is this new?

*Searched on 30 December 2026 and 1 January 2027. A search can miss things, so this is what turned up, not proof.*

**Most of the pieces were known:**

| Idea used here | Where it was before |
|---|---|
| Checking a lens by changing the model | The [Tuned Lens](https://arxiv.org/abs/2303.08112) paper erases the directions its lens relies on, and compares what that does to the lens and to the model. The [J-lens paper](https://transformer-circuits.pub/2026/workspace/) takes out or swaps single lens directions, and the J-lens does better there than the logit lens and the tuned lens. [neuron-lens](https://github.com/stdlogits/neuron-lens/blob/main/docs/findings/reading-neurons.md) compares the logit lens, the J-lens and the R-lens with what really happens when one neuron is turned up or switched off, at every depth of Qwen3 8B |
| Early in a model, an effect depends on the sentence | neuron-lens shows it for single neurons. [A Mathematical Theory of the Jacobian Lens](https://arxiv.org/pdf/2610.31955) and [When the Expected Jacobian Misleads](https://doi.org/10.5281/zenodo.22096417) look at what averaging the slopes loses |
| The J-lens is weak early on and in small models | The J-lens paper says so about early layers. [J-Lens: A Failed Replication on GPT-2](https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk/j-lens-a-failed-replication-on-gpt-2) and [The Jacobian Lens Does Not Certify at 1B](https://doi.org/10.5281/zenodo.21303812) test the next word in small models |
| A lens fitted to what the model says misses hidden steps | The J-lens paper shows it for the tuned lens, and [Neel Nanda's review](https://www.greaterwrong.com/posts/zFJ3ZdQwrTWE9jT5S/a-review-of-anthropic-s-global-workspace-paper) of it explains why. The removal lens has the same weakness |
| Taking the average state out of a reading | [The Centered J-lens](https://www.greaterwrong.com/posts/JCJWfr7t6sKy4cwWw/the-centered-j-lens-1) |
| Taking out one thing can mislead, because others cover for it | For parts of a model: [The Hydra Effect](https://arxiv.org/abs/2307.15771), [The Curse of Multiple Mediators](https://arxiv.org/abs/2606.27510) and [Conditional Co-Ablation](https://arxiv.org/abs/2607.01940), which takes the main part out first, much like the fairer key here does with words. For pieces of the input: [RISE](https://arxiv.org/abs/2602.01378) |
| Words cover for each other through attention | [GIM](https://arxiv.org/abs/2505.17630) describes this effect |
| Fitting a simple model to deletions | [ContextCite](https://arxiv.org/abs/2409.00729) does it for the parts of a prompt |
| What a feature is about and what it does can differ | [Sparse Autoencoders Encode Both Concepts and Functions](https://arxiv.org/pdf/2607.24645) and [Query Lens](https://arxiv.org/abs/2606.07617) |

**What did not turn up anywhere:**

1. Grading the words a lens names against taking out everything the model holds at a word, at several depths of several models.
2. A lens fitted on such removals, with or without the look-alike words blanked first.
3. That covering words can change which of two lenses comes out ahead.

So this project adds a test, a lens and a warning about the test. It doesn't add a new theory.

**Also close:**

- [R-lens](https://www.alignmentforum.org/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers) and [J++ lens](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/paper-j-lens-jacobian-filtering-enables-more-faithful): better slopes. [Causal Concept Swap Eval](https://github.com/wassname/causal-concept-swap-eval) ranks such lenses by how well swapping one of their directions changes an answer
- [Future Lens](https://arxiv.org/abs/2311.04897): reads the words a few places ahead out of one state. Like the tuned lens, it is fitted to what the model says, not to what changes when the state is taken out
- [Short Horizons and Sparse Concepts](https://arxiv.org/abs/2608.25347): what the J-lens measures, worked out on paper
- [MicroLens](https://arxiv.org/pdf/2611.13322): what can be read out of a state is not always what the model uses
- [AtP*](https://arxiv.org/abs/2403.00745): where slope-based guesses about swapping a state go wrong
- [Copy Suppression](https://arxiv.org/abs/2310.04625): the GPT-2 head that pushes down words that already appeared
- [Pre-Intervention Prediction of SAE Steering Side Effects](https://arxiv.org/pdf/2606.08365): how much a feature's effect changes between contexts

## The code, piece by piece

**Start with [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb)**: the whole idea on one sentence, in small steps.

| File | What it does |
|---|---|
| `lenskit/model.py` | loads a model and swaps the state at one word |
| `lenskit/effect.py` | runs a text with and without a thought |
| `lenskit/lens.py` | reads published lenses and fits our own |
| `lenskit/slope.py` | builds a J-lens from scratch, as a fair comparison |
| `lenskit/score.py` | scores a reading against what really happened |
| `lenskit/text.py` | gets the texts |
| `lenskit/rest.py`, `backup.py` | start in the middle of the model, and find the words that could cover for the removed one |
| `lenskit/sae.py` | reads public sparse autoencoders |
| `experiments/1_fit.py`, `2_evaluate.py` | fit the lenses, then score them on fresh text |
| `experiments/3_why.py`, `4_steps.py` | why the J-lens misses, and the hidden steps |
| `experiments/6_cutoffs.py` to `10_ordinary_words.py` | the checks |
| `experiments/11_backup_words.py` to `17_precision.py` | the tests of 31 December: covering words, single concepts, attention, the fair lens, rounding |
| `experiments/summary.py`, `summary_backups.py`, `figures.py` | print every number and draw every chart used here |
| `tests/check_fairer_key.py` | works out the fairer key a second time with separately written code. 144 of 144 readings agree |

```
pip install -r requirements.txt
python experiments/1_fit.py openai-community/gpt2 gpt2-small gpt2 J-lens 1,3,5,7,9 20000 out/gpt2 128 128
python experiments/2_evaluate.py openai-community/gpt2 gpt2-small gpt2 J-lens out/gpt2/lenses.pt results/gpt2
python experiments/summary.py results/gpt2
python experiments/11_backup_words.py openai-community/gpt2 gpt2-small gpt2 lenses/gpt2.pt out/backups
python experiments/15_fair_lens.py openai-community/gpt2 gpt2-small gpt2 lenses/gpt2.pt out/fair concepts
python experiments/summary_backups.py results/gpt2
```

Block numbers in the commands count from 0, and in all results from 1. The fitted GPT-2 lenses are `lenses/gpt2.pt` and `lenses/gpt2_fair.pt`.

## Who did what

The question and direction are by Tejas Khare, who also spotted the gap that led to the fairer test. The code, the runs and the first draft of this text were made with Claude, an AI assistant.

## Licence

MIT. The published lenses come from [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens) under their own licences.
