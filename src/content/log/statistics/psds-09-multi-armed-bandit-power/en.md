---
title: "Practical Statistics for Data Scientists (9)"
date: 2026-12-06T19:00:00+09:00
description: "Multi-armed bandits and explore vs. exploit, epsilon-greedy and Thompson sampling, power, effect size and sample size, and wrapping up Chapter 3"
tags: ["통계"]
draft: false
---
## Introduction

At the end of [Part 8](https://def-uk.github.io/log/statistics/psds-08-anova-chi-square-test), I only mentioned in passing that web experiments are less about proving significance and more about finding the best option and using it, so bandits fit them better. This time I cover those bandits, along with the last remaining sections of Chapter 3: power and sample size.

The first time I read it, all that stuck about bandits was "a smarter method than A/B testing," and for power, all I had was the definition from the glossary box memorized. If someone had asked me, "So how many visitors do you need for an experiment?", I don't think I could have answered. So this time I held on to one example from the book, ad copy on a website, and followed it all the way through.

## Three pieces of ad copy: which one should we show?

Say there are three pieces of ad copy, A, B and C, for the front page of a shopping site. Every time a visitor arrives, we show one of the three and count whether that person clicked. After showing each one to 50 people, 10 clicked on A, 2 on B and 4 on C. I took these numbers straight from the book's example, where arms A, B and C won that many times out of 50.

The click rate here is the share of people who clicked among those who saw it. A got 10 out of 50, which means about 20 out of every 100 people click, and we write that as 20%. In the same way, B is about 4 out of 100 (4%) and C about 8 out of 100 (8%).

The book explains this with a slot machine. There's a slot machine with several arms, and each arm pays out with a different probability. That's why it's called a multi-armed bandit. Moved to the web, each piece of ad copy is an arm and a click is the win.

Two extremes come to mind right away.

- Show only A: it has done best so far. But if B or C were actually better, we'd never find out.
- Keep showing all three equally: eventually it becomes clear. But in the meantime, even knowing B is weak, one in three visitors has to see B.

This is exactly the book's question: **how long should we keep this up?**

### Can't we just run an A/B test?

My first thought was to run a test the way I learned in Part 6. Comparing only A and C with Fisher's exact test gives a p-value of 0.15. Even though 10 versus 4 looks like quite a gap, the conclusion is that "chance can explain it."

The book lists three inconveniences of a traditional A/B test in this situation.

1. The conclusion is vague. There seems to be an effect, but not enough sample to clear the statistical bar. The p = 0.15 above is exactly that.
2. You can't use what you learn during the experiment. Even if A looks good, you have to keep dutifully showing B and C until the experiment ends.
3. You change your mind after the experiment ends. If you want to try a new copy D, you have to design the experiment again from scratch.

The book says these methods date from the 1920s and aren't very flexible, and that businesses care more about optimizing cost and results than about proving significance.

At first I thought a bandit was a more accurate version of an A/B test. But the goal itself is different. An A/B test is about "proving which copy is better," and a bandit is about "missing fewer clicks while the experiment runs." So I decided to remember a bandit as **a way to run the experiment and do business at the same time**.

## What if only one in ten visitors sees different copy?

The simplest method in the book is epsilon-greedy. The book explains it with two options, A and B; moved to three pieces of copy, it goes like this.

1. Every time a visitor arrives, draw a random number between 0 and 1.
2. If that number is smaller than epsilon (ε), show any one of the three.
3. If it's larger than ε, show the copy with the highest click rate so far.

The random number here is drawn from a uniform distribution. That means every value between 0 and 1 is equally likely, so with ε = 0.1 exactly about 10 out of every 100 visitors fall on the "any of them" side.

![How epsilon-greedy chooses which copy to show](./image/01.en.svg)

With ε = 0.1, the visitors who see the leading copy are 90 out of 100, plus about 3 who land on it by chance from "any of them," so about 93. Only the remaining 7 or so see the other two.

I found it interesting that ε is the only knob this algorithm has. With ε = 1 every visitor gets a random copy, so it's just an A/B test, and with ε = 0 it becomes a greedy algorithm that only ever shows the current leader. In the end, ε is **the share of visitors who are deliberately shown different copy**.

### Isn't ε = 0 the most efficient?

Honestly, at first ε = 0 seemed like the right answer. Showing the leading copy pays off, so why lose out on purpose?

But it doesn't work that way. Suppose the true click rates are A 20%, B 10% and C 25% (out of 100 people, 20, 10 and 25 would click respectively, and we don't know C is the best). If we show each one to the first three visitors and then only show the leader from then on, about half the time we get stuck on copy that isn't C.

The reason is simple. If the first visitor who sees C happens not to click, C's record stays at 0, and C never gets back on screen. A greedy algorithm gets trapped by the luck of its first few visitors. The occasional exploring that ε does is exactly the chance to correct that luck.

## Should B and C be shown equally often?

When epsilon-greedy shows different copy, it picks B and C with equal probability. But it felt a bit off to show B, which 2 of 50 clicked, as often as C, which 4 of 50 clicked. C still has a small chance of beating A, while B looks almost hopeless. Here the book introduces a method that goes one step further: Thompson sampling.

The idea is this. For each piece of copy, we keep a distribution for "the click rate is probably around here." Copy we've shown a lot has a narrow distribution; copy we've shown less has a wide one. Each time a visitor arrives, we draw one number from each of the three distributions, show the copy with the largest draw, and then update only that copy's distribution depending on whether they clicked.

The distribution used for this is the beta distribution. The book says it's the distribution commonly used to express prior information in the Bayesian approach. I understood it like this: when you know nothing, you start by treating everything from 0% to 100% as equally plausible, and then you simply add the number of people who clicked and who didn't.

- A: 10 of 50 clicked → Beta(11, 41)
- B: 2 of 50 clicked → Beta(3, 49)
- C: 4 of 50 clicked → Beta(5, 47)

![Beta distributions for the click rates of the three pieces of copy](./image/02.en.svg)

Drawing one number from each distribution in this state, the chance that A comes out largest is 95%, C 4.5% and B 0.6%. So of the next 100 visitors, 95 see A, four or five see C, and fewer than one sees B. C looks worse than A but isn't certain yet, so it gets an occasional chance; B is nearly hopeless, so it hardly appears.

Epsilon-greedy explores at a fixed rate, while Thompson sampling explores **only as much as the remaining possibility warrants**. As records pile up, the distributions narrow and the exploring shrinks on its own.

### Showing it to 1,000 visitors

Under the same conditions as before (true click rates A 20%, B 10%, C 25%), if we show copy to 1,000 visitors, how many click on average with each method? The top bar of the chart is the reference.

![Clicks out of 1,000 visitors for each method](./image/03.en.svg)

If we had known the answer and shown only C from the start, 250 of 1,000 would click. That's 25 out of 100, so 250 out of 1,000. Showing all three evenly at random gives an average click rate of just over 18 per 100, so 183 click, and we miss 67 clicks.

Bandits cut that loss a lot. Epsilon-greedy got 228 and missed 22; Thompson sampling got 234 and missed 16. The greedy algorithm (209) does better than random, but half the time it gets stuck on the wrong copy and misses 41.

Looking only at the last 100 visitors makes the gap clearer. Of those 100, the number who saw C stays at 33 for random, but it's 76 for epsilon-greedy and 86 for Thompson sampling. They gradually moved toward the better copy while the experiment ran.

The book says the advantage of bandits grows much larger with three or more treatments. As I covered in Part 8, handling three or more with traditional tests means first worrying about pairwise comparisons and alpha inflation, while with a bandit you just add one more arm. That's how I understood it.

## If we still need proof, how many people do we need to show it to?

The point of a bandit was "missing fewer clicks." But sometimes you have to prove in a report that "the new copy is definitely better." Then it's back to an A/B test, and the problem is that you have to decide before the experiment how many visitors to collect.

Cut it down to two pieces of copy and say that in reality 20 of 100 people click on A and 30 of 100 click on B. The difference between the two click rates is 10 per 100 people, and since it's one percentage minus another, we write it as 10%p (percentage points). If we show each one to ten people, can we notice this difference?

The book makes the same point with baseball hitters. A .350 hitter and a .200 hitter can be told apart after a few at-bats, but telling a .300 hitter from a .280 hitter takes far more at-bats. The smaller the difference, the more you need to watch, which matches intuition too.

### What is power, anyway?

The book's definition is this.

> Power: the probability of detecting a given effect size with a given sample size

Effect size here is the smallest difference you want to catch. In this example it's 20% versus 30%, so 10%p. Detecting it means rejecting the null hypothesis of "no difference" in a hypothesis test.

At first I read power as "the probability that the test result is right." But looking at the definition again, it's the probability that the test says "there is a difference" assuming there really is one. That's the exact opposite side of the p-value from Part 6, which was a probability calculated assuming there is no difference. So I decided to remember them together as **the p-value assumes there isn't, power assumes there is**.

Looked at through the confusion matrix from Part 6, it's even neater. Saying there's no effect when there really is one was a Type II error (FN), so power is 1 − the probability of a Type II error, which corresponds to recall in a classification model.

### So how do we get the power?

The book introduces a way to find power by simulation. Moved to this example, it goes like this.

1. Make fake copy A with a 20% click rate and fake copy B with a 30% click rate. Picture one box with twenty 1s (clicks) and eighty 0s (no click), and another with thirty 1s and seventy 0s.
2. Draw n times from each box. That's like showing each copy to n visitors.
3. Run a hypothesis test on the two results and note whether it came out significant.
4. Repeat steps 2 and 3 many times. The share that came out significant is the power.

With a 5% significance level and a one-sided test, varying n gives the following. A power of 18% means that if you ran this experiment 100 times, only 18 would come out "different."

| Visitors shown each copy | Power |
| --- | --- |
| 10 | 12% |
| 20 | 18% |
| 50 | 32% |
| 115 | 54% |
| 230 | 80% |

![Power with 20 visitors each versus 230 visitors each](./image/04.en.svg)

Showing each copy to ten people catches the difference only 12 times out of 100, even when it's real. To reach the commonly used standard of 80% power, you need 230 per copy, 460 in total.

The figure shows why. With 20 each, the results from "the world with no difference" and "the world with a difference" almost completely overlap. With 230 each, both distributions narrow and pull apart, and the blue area to the right of the cutoff grows to 80%.

For a website, 460 people come in quickly. But stopping here would make it too easy; the book's real example is an ad with a far lower click rate.

## We showed it to 300 people each, so why don't we know anything?

Real ad click rates are often around 1%. The book's example is also an ad with a current click rate of 1.1%, meaning 11 out of 1,000 people click. We want to raise that by 10% with a new ad to 1.21% (12.1 out of 1,000). After showing each ad to 300 people, 3 clicked the old ad and 5 clicked the new one.

Anyone can see that's not a significant difference. But this experiment's power was only 6.5% to begin with. With a 5% significance level, it's an experiment that says "different" about as often when there really is a difference as when there isn't. It was an experiment that couldn't catch anything, even before seeing the results.

### Would 2,000 each do it?

So the book raises the sample to 2,000 per ad and this time assumes the new ad is 50% better (1.1% → 1.65%) and tries again. The result is 19 for the old ad and 34 for the new one, and the book says it's still not significant.

The power of this setup is 45%. Even with a real 50% difference it catches it only 45 times out of 100, so it's worse than a coin flip. I understood that what the book really wanted to say was "even a few thousand isn't enough."

### Fix three and the fourth follows

The book sums up four elements that go into a power calculation.

- Sample size
- Effect size you want to detect
- Significance level
- Power

Fix any three of these and the remaining one is determined. Usually it's the sample size you don't know, so you fix the other three and work the sample size out backward. Plugging in the click-rate example gives this.

| What you fix | Value |
| --- | --- |
| Effect size | 1.1% → 1.21% (10% increase) |
| Significance level | 5% (one-sided) |
| Power | 80% |
| Sample size | about 116,602 per ad |

If you set the difference to catch at 50% (1.1% → 1.65%), the required sample drops to 5,488 per ad. That's not because the ad got better; you changed the goal to "it's enough to catch a difference this big."

At first I was confused about why raising the goal shrinks the sample. Thinking about a scale made it click. You can tell whether you gained 5 kg by weighing yourself roughly once, but to know whether you gained 100 g you have to weigh yourself precisely several times. Your weight is the same; the smaller the difference you want to know, the more carefully you have to measure.

There's a price, though. If you collect only 5,488 each to catch a 50% difference and the real improvement is just 10%, this experiment will almost never catch it. So I understood that the effect size is set by the standard "it has to improve at least this much to be worth switching ads."

![Required sample size per group by effect size](./image/05.en.svg)

Setting the difference to catch five times larger cut the required sample to about one twentieth. Sample size is roughly inversely proportional to the square of the effect size, so if the difference is halved, you need four times the sample.

Comparing with the earlier 20% versus 30% example drives it home. There, 230 per copy was enough; here it's over 110,000. When the click rate is as low as 1%, clicks themselves are rare events, and finding a difference of just over 1 per 1,000 people takes 500 times as many visitors. Now I understand why experiments that try to prove a small improvement are so expensive.

## Wrapping up

Once I'd organized it, this part also turned out to be a story of asking a few questions in order.

1. Which of the three pieces of ad copy should we show? Showing only one risks missing better copy, and showing them all evenly misses lots of clicks.
2. What if we decide with an A/B test? It tends to end inconclusively, and you can't use what you already know while it runs.
3. Then what? Move toward the better copy while the experiment is still running (multi-armed bandit).
4. How much should we explore? Show different copy only to a share ε of visitors (epsilon-greedy). With ε = 0 you get trapped by the luck of the first few visitors.
5. Something smarter? Give chances in proportion to what's still unknown (Thompson sampling, beta distribution).
6. If we need proof, how many people should see it? Enough that the chance of catching a real difference (power) is high enough.
7. For click rates of 20% versus 30%? 230 per copy for 80% power.
8. To prove a 10% lift from a 1.1% click rate? Over 110,000 per ad. The smaller the difference, the sample grows with its square.

I plan to remember bandits as "experimenting while doing business" and power as "the other side of the p-value, a probability calculated assuming there is a difference." From now on, when an experiment comes out not significant, I think I'll ask "what was this experiment's power?" before drawing any conclusion.

Reference: Peter Bruce et al., *Practical Statistics for Data Scientists* (2nd ed.), Chapter 3, sections 3.10\~3.12
