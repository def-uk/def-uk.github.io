---
title: "Practical Statistics for Data Scientists (8)"
date: 2026-11-29T22:00:00+09:00
description: "Why you shouldn't compare many groups two at a time, analysis of variance (ANOVA) through permutation tests and the F-statistic, and the chi-square test and Fisher's exact test"
tags: ["통계"]
draft: false
---
## Introduction

In [Part 6](https://def-uk.github.io/log/statistics/psds-06-experiments-significance-testing) and [Part 7](https://def-uk.github.io/log/statistics/psds-07-t-test-multiple-testing-dof) I worked through A/B testing and learned that with just A and B, you can shuffle the labels or use a t-test. But the very next section brought in A/B/C/D, and I got stuck. I figured you could just do the two-group thing several times, but the book says no and pulls out a new name: "analysis of variance".

The first time I read it, words like F-statistic, degrees of freedom and sum of squares came pouring out in tables, and I lost track of what we were even trying to do. So this time I held on to one question, "how do I pick one person out of four?", and followed it through again. I'm covering the chi-square test that comes after it as well.

## They're four different people, but are they really different?

Say you've met each of four people five times. Every time, you note down how many minutes the conversation kept going, and you want to use that to pick the person you get along with best. But even with the same person, depending on how the day goes, some meetings end quickly and some go on for ages.

The book's example has exactly this shape. Four web pages are shown to visitors at random, and for each page the time spent (in seconds) by five visitors is recorded.

|  | Page 1 | Page 2 | Page 3 | Page 4 |
| --- | --- | --- | --- | --- |
|  | 164 | 178 | 175 | 155 |
|  | 172 | 191 | 193 | 166 |
|  | 177 | 182 | 171 | 164 |
|  | 156 | 185 | 163 | 170 |
|  | 195 | 177 | 176 | 168 |
| Mean | 172.8 | 182.6 | 175.6 | 164.6 |

Looking only at the means, Page 2 is the longest and Page 4 the shortest. So do we just pick #2 and call it done? The conversations with #2 may have run longer on average because you really get along, or simply because the days you happened to meet were all good days.

(The mean row of the book's table says 172, 185, 176, 162 with a grand mean of 173.75, but when I averaged the five values myself I got the numbers above, and a grand mean of 173.9. The sums of squares in the R output later on match the values I calculated, so this post uses the means computed from the data.)

## Can't we just compare them two at a time?

My first thought was to reuse what I learned in the previous post. #1 vs. #2, #1 vs. #3… pair them up two at a time and test each pair. With four, that's 6 pairs. Doing it this way is called a pairwise comparison.

But when you keep comparing several people, this one looks good and that one looks good too. The more you look, the more strengths and weaknesses you notice, and one of them is bound to look big just by chance. Testing works the same way. If each comparison has a 5% chance of being fooled by chance, **the more comparisons you make, the more the chance of being fooled at least once piles up**.

If the 6 comparisons were independent, the chance of getting "there's a difference" at least once is 1 − 0.95⁶ ≈ 26.5%. When I actually drew all four groups from the same distribution and ran the 6 pairwise t-tests 20,000 times, it came out to about 20%. It's lower than the calculation because the same group shows up in several pairs, so the comparisons aren't independent of each other. Either way, it's far too big to treat as 5%.

![Number of pairwise comparisons and the chance of error](./image/01.en.svg)

This is the same thing as the alpha inflation from the previous post. If one test is a lottery ticket with a 5% chance, comparing two at a time means buying six tickets.

## Turning it into a single question

So the book changes the question itself. Instead of asking "who is better than whom?" six times, ask "are the four even different in the first place?" just once. In people terms, before picking anyone, you first check whether the differences among the four are bigger than the day-to-day ups and downs.

A test that looks at all the groups at once like this is called an omnibus test, and the omnibus test that compares means is analysis of variance, ANOVA. The null hypothesis has the same shape as in Part 6.

- Null hypothesis: the mean time spent on all four pages is the same. The page labels mean nothing.
- Alternative hypothesis: at least one is different.

It's worth remembering that the alternative is "at least one", not "all of them are different". Even if ANOVA comes out significant, it doesn't tell you which one is different.

## Shuffling labels, this time four of them

### What does "four resamples of five values each" mean?

This sentence in the book's procedure didn't read well for me at first. Unpacked, it's exactly the label shuffle from Part 6; the labels just went from two to four.

1. Put all 20 values in one box.
2. Shuffle them well and deal them into four piles of five. These are the "four resamples of five values".
3. Take the mean of each pile, and record how spread out the four means are (their variance).
4. Repeat steps 2\~3 thousands of times.

### We're comparing means, so why measure variance?

Because it's called analysis of variance, at first I thought it compared the variances of the data. What it really looks at is **how far apart the four means are from each other**, and the variance of the means expresses that as a single number. With two groups, one difference between the means was enough, but with four there are 6 differences, so we needed a way to bundle them into one number.

The variance of the four means in the actual data (172.8, 182.6, 175.6, 164.6) is 55.4. We compare this with the variances produced by shuffling.

```py
import numpy as np

pages = np.array([[164, 172, 177, 156, 195],
                  [178, 191, 182, 185, 177],
                  [175, 193, 171, 163, 176],
                  [155, 166, 164, 170, 168]])
observed = pages.mean(axis=1).var(ddof=1)   # 55.4

rng = np.random.default_rng()
perm = [rng.permutation(pages.ravel()).reshape(4, 5).mean(axis=1).var(ddof=1)
        for _ in range(10000)]
np.mean(np.array(perm) >= observed)          # about 0.08
```

![Distribution of the variance of shuffled means](./image/02.en.svg)

About 8% of the shuffled variances came out at 55.4 or more (it varies a little from run to run, and the book's R lmPerm result is 0.093). That means even if the labels mean nothing, a difference this big shows up about once in every twelve tries. Since that's bigger than the 5% significance level, there isn't enough evidence to say the four pages are different. #2 looked best, but luck on the day explains it well enough.

## The F-statistic: difference between people ÷ day-to-day ups and downs

Just as we could use a t-test instead of a permutation test to compare two groups, ANOVA also has a way to compute things straight from a formula. That's the F-statistic. When I saw Df, Sum Sq and Mean Sq lined up in the R output, I was intimidated at first, but once I broke it down there was only one idea.

### Breaking a single value apart

The 164 seconds of Page 1's first visitor can be split up like this.

- Start from the grand mean: 173.9
- The difference from being on Page 1 (treatment effect): 172.8 − 173.9 = −1.1
- That visitor's own wobble (residual): 164 − 172.8 = −8.8
- Put together, 173.9 − 1.1 − 8.8 = 164

This is what the book calls the decomposition of variance. In people terms, it's "time talking with #1 that day = my usual conversation time + the difference that comes from it being #1 + how the day went". (The book's example shows 173.75, −1.75 and −8, because of the table-mean discrepancy I mentioned earlier.)

### Comparing two kinds of wobble

If you split all 20 values this way, the wobble falls into two lumps: how far each group mean is from the grand mean (the difference between groups), and how far each value is from its own group mean (the wobble within groups).

![Difference between groups and wobble within groups](./image/03.en.svg)

Square each and add them up, and you get the sum of squares (SS). Calculated by hand, it looks like this.

|  | Sum of squares (SS) | Degrees of freedom (Df) | Mean square (MS = SS ÷ Df) |
| --- | --- | --- | --- |
| Between groups (Page) | 831.4 | 3 | 277.1 |
| Within groups (residual) | 1618.4 | 16 | 101.2 |

F is the ratio of these two mean squares.

> F = MS(between groups) ÷ MS(residual) = 277.1 ÷ 101.2 ≈ 2.74

So I decided to remember F as **"how many times the day-to-day ups and downs is the difference between people?"**. It has the same shape as remembering t as "how many times the wobble" in the previous post. If the null hypothesis is true, the between-group wobble also ultimately comes from day-to-day ups and downs, so F stays around 1. The bigger F is, the less the ups and downs alone can explain it.

If the data follow a normal distribution, F follows the F-distribution, and you can get the p-value from it directly. In scipy it's one line.

```py
from scipy import stats
stats.f_oneway(*pages)   # F=2.74, p=0.0776
```

It matches R's aov result (F 2.74, p 0.0776). It's a little different from the permutation p-value (0.08\~0.09) because the F-distribution side is calculated on top of the normality assumption. Both reach the same conclusion: not significant.

### Why are the degrees of freedom 3 and 16?

In the previous post I summed up degrees of freedom as "the number of slots you can set freely", and that same feel works here. Once the grand mean is fixed at 173.9, you can freely set only three of the four group means; the last one is decided automatically. So the between-group degrees of freedom are 4 − 1 = 3.

The residuals follow the same logic. Once a group mean is fixed, only 4 of the 5 values in that group are free. 4 groups × 4 = 16, and 20 − 4 gives the same. I understood this to be the reason you divide the sums of squares by degrees of freedom rather than by the number of values. Dividing by the number of values that can actually move is what makes comparing the two wobbles fair.

### If there's one more factor

So far we've looked at only one factor, "which page". That's one-way ANOVA. If you had also noted whether each meeting was on a weekend or a weekday, there would be two factors, and that's when you use two-way ANOVA.

The method is the same. It just also splits out the interaction, alongside the person effect and the day-of-week effect. For example, if conversations with #2 run long only on weekends, that's neither a person effect nor a day effect, but an effect of the combination of the two. The book says this is the first step toward the regression models of Chapter 4 and moves on quickly.

## What about when you're counting? The chi-square test

So far we've had numbers you can average, like "how many minutes did we talk". But if the data count yes/no, like "did someone say let's meet again", you have to compare counts instead of means. That's where the chi-square test comes in.

The book's example shows three web headlines to 1,000 people each and counts the clicks.

|  | Headline A | Headline B | Headline C |
| --- | --- | --- | --- |
| Click | 14 | 8 | 12 |
| No click | 986 | 992 | 988 |

A got almost twice as many clicks as B, so at first I thought A was better. But here too we have to set up the null hypothesis first.

### If there were no difference, how many should there have been?

The null hypothesis is "all three headlines have the same click rate". In that case, applying the overall click rate of 34/3,000 as is, each headline should have gotten 1,000 × 34/3,000 ≈ 11.33 clicks. That's the expected value, and the expected value for no click is 1,000 − 11.33 = 988.67.

Now we just measure how far reality is from the expected values. For each cell we compute the Pearson residual.

> R = (observed − expected) ÷ √expected

|  | Headline A | Headline B | Headline C |
| --- | --- | --- | --- |
| Click | 0.792 | −0.990 | 0.198 |
| No click | −0.085 | 0.106 | −0.021 |

![Clicks per headline and the expected value](./image/04.en.svg)

Square these residuals and add them all up, and you get the chi-square statistic, which is 1.666 here. At first I didn't see why you divide by √expected, but without it, a difference of 3 around 988 and a difference of 3 around 11 get added with the same weight. I understood that you divide to reflect that 3 out of 11 is a much bigger difference than 3 out of 988.

So the chi-square statistic turns **"did it come out as expected?" into a single number**.

### Shuffling again

The way to judge whether 1.666 is big is exactly the same as with ANOVA. Shuffle a box with 34 cards marked 1 and 2,966 marked 0, draw 1,000 cards three times, and compute the chi-square statistic from those click counts, over and over. When I did it 20,000 times, about 48% came out at 1.666 or more (the book's R result is 0.4853).

The 14 vs. 8 that looked like a twofold difference was actually at a level that happens by chance about every other time. There were 3,000 visitors but only 34 clicks, so it's the same situation as what I summed up in Part 6: even if there seems to be a lot of data, when the number of events the decision rests on is small, it's hard to detect a difference.

### Without shuffling, by formula: the chi-square distribution

Like F, the chi-square statistic can be approximated with a theoretical distribution. The shape of the chi-square distribution is set by its degrees of freedom, and for a contingency table the degrees of freedom are (number of rows − 1) × (number of columns − 1). Here that's (2 − 1) × (3 − 1) = 2.

The reason it's 2 follows the same logic as ANOVA. Once the row totals (34 clicks, 2,966 no clicks) and column totals (1,000 each) are fixed, deciding just two of the three click cells fills in every remaining cell automatically.

![Chi-square distribution with 2 degrees of freedom and the observed value](./image/05.en.svg)

```py
clicks = np.array([[14, 8, 12],
                   [986, 992, 988]])
stats.chi2_contingency(clicks, correction=False)   # 1.666, p=0.4348, df=2
```

The p-value of 0.4348 is a bit smaller than the 0.48 from shuffling. That's because the chi-square distribution is an approximation, not the actual distribution.

### Fisher's exact test: counting every possible case

Then what about the exact value instead of an approximation? Fisher's exact test lists every possible table with the row and column totals held fixed, and calculates exactly how likely each one is. It's the same idea as counting all 20 ways to split 6 students in the class-label example from Part 6.

In this example it's the number of ways to split 34 clicks across three headlines, so I could count them all directly. Adding up the probabilities of all tables at most as likely as the observed one gives 0.4824, the same as the book's R fisher.test result. It's also almost identical to the permutation test (0.48).

According to the book, Python has no easy-to-use implementation of this test, so I checked the number above with code that adds up the cases directly. When the counts in the cells are very small (single digits, especially 5 or fewer), the chi-square approximation gets shaky, and that's when it's said to be especially useful.

### When the digits are too uneven

The book has an interesting case. In 1991, Imanishi-Kari, a researcher at Tufts University, was accused of fabricating research data, and what the investigators looked at was the middle digits of the numbers. The first digit clusters depending on the size of the value and the last digit is affected by rounding, but the middle digits should come out evenly from 0\~9.

![Frequency of middle digits](./image/06.en.svg)

There were 315 digits, so if they were even each digit should have appeared 31.5 times, but 1 appeared 71 times and 2 only 7 times. Running a chi-square test myself gives a statistic of about 174.4 (9 degrees of freedom) and a p-value smaller than 10⁻³². It caught the fact that when people make up numbers to "look random", they actually end up favoring certain digits.

But at the end, the book adds that Imanishi-Kari was eventually cleared after a long investigation. What the chi-square test said was only "these digits did not come out evenly"; why they're uneven is a separate question. It's the same point as in Part 6, where I summed up that a p-value only tells you "it's not chance".

## But do we use this much in data science?

The book's answer was, unexpectedly, "less than you'd think". The goal of a web experiment is usually not to prove significance but to find the best option and use it, and for that the multi-armed bandit in section 3.10 is said to be a better fit. If the goal is to pick one person out of four, it's like how spending more time with the one you click with as you go is more realistic than proving that "the four are different".

It does have its own uses, though. It's used to calculate how large a sample you need in experiments where events are rare, like click rates, and as a filter before deeper analysis. For example, checking whether crimes cluster in certain areas more than chance would suggest in spatial data.

In machine learning it's used for feature selection. It looks at whether a feature's distribution leans toward certain classes more than chance would, and scikit-learn's `SelectKBest(chi2)` ultimately computes "did it come out as expected?" for each feature and uses that as the score.

## Wrapping up

Once I'd organized it, this part too turned out to be a story of asking a few questions in order.

1. Which of the four is best? Going by the means it's #2, but that could be luck.
2. Can't we just compare them two at a time? With 6 comparisons, the chance of being fooled by chance is over 20%, not 5% (alpha inflation).
3. Then what? Ask "are the four different at all?" just once (an omnibus test, ANOVA).
4. How do we check that? Shuffle the 20 values into four piles and see whether the variance of the means gets as big as the real one. In the book's example, p ≈ 0.08, so it wasn't significant.
5. And by formula? F = between-group mean square ÷ within-group mean square. How many times the day-to-day ups and downs the difference between people is.
6. What if it's counts instead of time? Measure how far things are from the expected values with the chi-square statistic.
7. How do we judge that? Shuffle (permutation test), approximate with a distribution (chi-square distribution), or count every case (Fisher's exact test).
8. Once it's significant, are we done? No. Which one is different, and why, has to be looked at separately.

I plan to remember ANOVA as "difference between people ÷ day-to-day ups and downs" and chi-square as "did it come out as expected?". Both just extend the label shuffle from Part 6 to several groups, so when I get confused, I can go back to picturing everything in a box being shuffled.

Reference: Peter Bruce et al., *Practical Statistics for Data Scientists* (2nd ed.), Chapter 3, sections 3.8\~3.9
