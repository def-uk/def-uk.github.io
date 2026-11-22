---
title: "Practical Statistics for Data Scientists (7)"
date: 2026-11-22T22:50:00+09:00
description: "The t-test and t-statistic, multiple testing and alpha inflation, the Bonferroni adjustment and false discovery rate (FDR), degrees of freedom and n−1, and dummy variables."
tags: ["통계"]
draft: false
---
## Introduction

In the [previous post](https://def-uk.github.io/log/statistics/psds-06-experiments-significance-testing) I worked through permutation tests all the way to p-values. But as I kept reading Chapter 3, the t-test, multiple testing, and degrees of freedom came one after another, and the three felt so disconnected that nothing stuck once I'd finished. Degrees of freedom in particular: I had only memorized the number "n−1" and couldn't have explained why you subtract 1.

So this time, too, I decided to carry on with the Class 1 / Class 2 example from the [previous post](https://def-uk.github.io/log/statistics/psds-06-experiments-significance-testing). Run a t-test on the same class scores, add more subjects to look at multiple testing, then use those scores to work out degrees of freedom. I figured that would string the three together into one line.

## We have permutation tests, so why learn the t-test?

The conclusion of the [previous post](https://def-uk.github.io/log/statistics/psds-06-experiments-significance-testing) was "shuffle the labels and you can see the range of chance". Then you can just shuffle, so at first I didn't get why we bother learning the t-test separately.

The book explains it with history. In the 1920s and 30s, when hypothesis testing was being developed, shuffling data thousands of times was practically impossible. There were no computers. So statisticians found a way to approximate "the distribution you get from shuffling" with a formula, and that is Gosset's **t-distribution**.

So the t-test doesn't check something different from the permutation test. It's the way people answered the same question (is this difference within the range of chance?) by hand. At first I thought they were completely different tests and got stuck on "which one is right?", but once I understood it as reaching the same answer by a different road, it fell into place.

### Is a 10-point gap big or small?

In the [previous post](https://def-uk.github.io/log/statistics/psds-06-experiments-significance-testing), Class 1 (90, 70, 85) and Class 2 (60, 75, 80) differed by 10 points on average. But just looking at a 10-point gap in means, you can't tell whether it's a big difference.

Even the same 10 points means something completely different depending on how spread out the scores are within each class. If, like the original classes, scores within one class range from 60 to 90, a 10-point gap flips as soon as a few students change. On the other hand, if everyone in Class 1 scored 81–83 and everyone in Class 2 scored 71–72, nobody would call that 10-point gap chance.

![The same 10-point gap gives very different t values depending on spread](./image/01.en.svg)

That's why you divide the difference by the wobble (the standard error). That is the t-statistic, and I decided to remember it as "**how many times the wobble is the gap?**". For the original classes, the 10-point gap is about 1.2 times a wobble of about 8.5 points, so it's nothing much; in the tightly packed case, the same 10 points is about 13 times the wobble, so it's a clear difference.

> t-statistic: a standardized test statistic, the difference in means divided by its standard error

At first I understood it as "a big difference in means is significant". That was exactly why, in the [previous post](https://def-uk.github.io/log/statistics/psds-06-experiments-significance-testing), "a 35-second gap but not significant" puzzled me. You have to judge the difference against the wobble, not on its own.

This is also where I understood why the book keeps stressing the "standardized form". Scores and seconds all come in different units, so only by dividing by the wobble to remove the units can any data be compared against one and the same t-distribution.

### Running a t-test on the class example

In Python it's a single line with scipy. The book uses the same function.

```py
from scipy import stats

class1 = [90, 70, 85]
class2 = [60, 75, 80]

res = stats.ttest_ind(class1, class2, equal_var=False)
print(res.statistic, res.pvalue / 2)  # one-tailed, so divide by 2
```

The result is t ≈ 1.18 and a one-tailed p-value ≈ 0.15. In the [previous post](https://def-uk.github.io/log/statistics/psds-06-experiments-significance-testing), the permutation p-value I got by counting all 20 cases was 0.20. The numbers differ a bit because the t-test approximates the "shuffled distribution" with a formula, and with only 3 students per class, the approximation gets rough.

In the book's web page example, the t-test p-value is 0.1408 and the permutation tests give 0.121 and 0.126, so they come out almost the same. The conclusion is the same, too: both say "this difference could easily come from chance".

Here the book makes the data scientist's position clear. On the formula side there are a huge number of variations to consider, but there's no need to cling to those details like an academic preparing a paper. If you can get the answer by resampling, you can worry less about whether the data is numeric or binary, or whether the sample sizes are balanced.

## What happens when you compare 20 subjects

This time, say Class 1 and Class 2 are actually exactly the same (a situation where the null hypothesis really is true). But instead of comparing only Korean class, you compare 20 subjects one by one. The significance level is the usual 0.05.

At first I thought, "each subject is only wrong 5% of the time, so overall it'll be wrong about 5% too". But do the math and that's not it at all. The probability of correctly getting "no difference" for one subject is 0.95, and the probability of getting all 20 subjects right is 0.95 multiplied 20 times.

$$
0.95^{20} \approx 0.36
$$

So even though the classes are identical, **the probability of a "significant difference" in at least one subject is 1 − 0.36 = 0.64**. Six times out of ten you'll make a fake discovery like "Class 2 is bad at math". When I simulated it myself, making 20 unrelated variables and testing 5,000 times, I also got about 63%.

![Probability of at least one significant result as the number of tests grows](./image/02.en.svg)

The way the chance of a Type I error balloons as you run more tests is called **alpha inflation**. I decided to remember it as "each test is one lottery ticket with a 5% chance". One ticket almost never wins, but if you buy twenty, it's no surprise that one of them does.

### Isn't this the same story as overfitting?

A thought I had while reading: this structure is exactly the same as overfitting in machine learning. The more variables you add, and the more models you try, the more likely one of them happens to fit the data by chance. The book also groups multiple testing and overfitting together as the same problem.

There's apparently a saying in statistics that if you torture the data long enough, it will eventually confess to anything, and that's what this is about. And the reason supervised learning sets aside a holdout set is precisely to prevent this. Only if a model also works on data it never saw during training can you believe it isn't chance.

### Then just make the bar stricter

The fix was simpler than I expected. If you're going to run many tests, make the bar for each one that much stricter. The simplest is the Bonferroni adjustment, which divides the significance level by the number of tests.

For 20 subjects, you use 0.05 ÷ 20 = 0.0025 as the threshold. Then the probability that even one of the 20 subjects gets flagged falsely comes back to about 4.9%, under 5% again (4.4% in my simulation). That's why the blue line in the figure above stays stuck to the floor no matter how many tests you add.

Of course, it isn't free. A stricter bar makes it easier to miss a real difference. In the terms of the [previous post](https://def-uk.github.io/log/statistics/psds-06-experiments-significance-testing), you cut Type I errors in exchange for more Type II errors.

There's also a method for when you have Class 1, 2, and 3 and want to compare every pair: "1 vs 2", "2 vs 3", "1 vs 3". It's called Tukey's HSD, and apparently it shuffles the data and uses "the largest difference that can occur between group means" as the benchmark. You could say it builds the fact that you're comparing several pairs at once into the calculation from the start.

### The false discovery rate is the flip side of precision

The glossary lists the false discovery rate (FDR), and at first I couldn't tell how it differs from Type I error. The Type I error rate is "the share wrongly flagged among things with no difference", while FDR is "the share that are fake among the things I found significant". The denominators are different.

Looking at it through the confusion matrix from the [previous post](https://def-uk.github.io/log/statistics/psds-06-experiments-significance-testing) cleared it up right away. A Type I error was an FP, and FDR is the share of FP among everything judged positive, i.e. FP ÷ (FP + TP). That is exactly **1 − precision**.

|  | The group it's measured over | In confusion-matrix terms |
| --- | --- | --- |
| Type I error rate (α) | Everything that truly has no difference | FP ÷ (FP + TN) = false positive rate |
| False discovery rate (FDR) | Everything I called "significant" | FP ÷ (FP + TP) = 1 − precision |

Apparently this concept became especially important in genomics, where thousands of genes are tested at once. Test thousands of times and Bonferroni makes the bar so strict you find nothing, so I understood that you choose to manage "what percentage of my discoveries are fake" instead.

### The book's conclusion

The more questions you ask, the more chances you have to be fooled by chance, and the book says that's one reason research results fail to replicate. As an example, in 2011 Bayer tried to replicate 67 scientific studies and only 14 fully replicated. Nearly two-thirds didn't.

That said, the book says data scientists don't use adjustment procedures like Bonferroni every time. Those procedures are for situations with a fixed structure, like "comparing the means of three classes", so they're hard to apply as-is to real exploratory analysis. The attitude the book lays out is roughly this.

- For predictive models, check with cross-validation and holdout data.
- Without such data, stay aware that the more you handle the data, the more room chance has to creep in.
- Use resampling or simulation to build a "no relationship at all" baseline and compare your results against it.

## Degrees of freedom: the number of slots you can set freely

Honestly, I had only memorized degrees of freedom as the formula "n−1". So if someone asked "why subtract 1?", all I could say was "that's just how it is".

Thinking about it with class scores made it click right away. Say you already know that Cheolsu, Younghee, and Minsu averaged 80 points. Cheolsu's and Younghee's scores can be anything. But the moment those two are set to 90 and 70, Minsu can't be anything but 80.

![If you know the mean, the last slot is fixed](./image/03.en.svg)

The moment you use one piece of information, the mean, one slot gets locked. So even with n values, only n−1 can vary freely, and that is the **degrees of freedom**. I decided to remember it as "the number of slots you can set freely".

> Degrees of freedom (d.f.): for a statistic computed from sample data, the number of values that are free to vary

### Why divide the variance by n−1?

Dividing by n−1 instead of n when computing the sample variance is for the same reason. The book only says that dividing by n slightly underestimates the population variance and moves on, so I counted it out myself with a tiny example to see if that's really true.

If the population is {1, 2, 3}, the true variance is 0.67. There are 9 ways to draw 2 values from it (with replacement), and the "sum of squared deviations from the sample mean" for each sample looks like this.

| Sample | Count | Sum of squared deviations |
| --- | --- | --- |
| (1,1), (2,2), (3,3) | 3 | 0 |
| (1,2), (2,1), (2,3), (3,2) | 4 | 0.5 |
| (1,3), (3,1) | 2 | 2 |

The average sum of squared deviations is (0×3 + 0.5×4 + 2×2) ÷ 9 = 0.67. Divide that by n = 2 and you get 0.33, only half the true variance; divide by n−1 = 1 and you get 0.67, exactly right.

The reason it comes out small is that the deviations are measured from the sample mean, not the population mean. The sample mean is calculated to fit that particular sample, so the sample values always look closer to the mean than they really are. I understood it as: you already used one slot computing the mean, so dividing by the remaining number of slots, n−1, makes it fair.

That said, the book says this doesn't matter much in data science. With thousands or tens of thousands of data points, dividing by n or by n−1 makes almost no difference. And you rarely run formal statistical tests in the first place.

It also surprised me that the book's t-test output shows a fractional degrees of freedom like df = 27.693. Apparently that's because Welch's t-test, which assumes the two groups have different variances, adjusts the degrees of freedom. Passing equal_var=False in scipy is exactly this method.

### Where it still matters: dummy variables

There's one place where degrees of freedom really matters in data science too: when you turn a categorical variable into 0/1 indicators (dummy variables) for regression.

Say you put a student's class (Class 1, 2, 3) into a regression. Making just two indicators, "is Class 1" and "is Class 2", already captures all the information. If both are 0, it can only be Class 3. It's the exact same structure as Minsu's score being fixed once you know the mean.

| Student | Class | Is Class 1 | Is Class 2 |
| --- | --- | --- | --- |
| Cheolsu | Class 1 | 1 | 0 |
| Jieun | Class 2 | 0 | 1 |
| Daeun | Class 3 | 0 | 0 |

Add "is Class 3" as well and the three indicators always sum to 1, so one can be computed perfectly from the other two. This is called multicollinearity, and the regression fails because it can't pin the coefficients down to a single answer. The book explains it with days of the week: there are 7 days, but 6 indicators are enough.

That turned out to be why pandas' get_dummies has a drop_first=True option. Plain one-hot encoding makes as many columns as there are categories, but when you feed it into a linear regression you need to drop one. I finally learned the reason behind an option I'd been using without thinking.

## Wrapping up

This time, too, it ended up being a story of chaining a few questions together.

1. We have permutation tests, so why the t-test? Back when there were no computers, the t-distribution was a formula approximating the shuffled distribution.
2. Is a 10-point gap in means big? It depends on the spread. The gap divided by the wobble is the t-statistic.
3. What about the class example? t ≈ 1.18, one-tailed p ≈ 0.15. The same conclusion as the permutation test (0.20).
4. What if you compare all 20 subjects? Even with identical classes, there's a 64% chance one comes out "significant" (alpha inflation).
5. How do you prevent it? Divide the threshold by the number of tests (Bonferroni). The cost is missing real differences more easily.
6. How is FDR different from Type I error? The denominator. FDR is 1 − precision.
7. What do data scientists do? Check with holdout data, and stay aware that the more you handle the data, the bigger chance gets.
8. Degrees of freedom? Knowing the mean locks one slot. That's why variance divides by n−1.
9. Where do degrees of freedom matter in data science? Dummy variables. With k categories, you need k−1 indicators.

I thought the three topics had nothing to do with each other, but following them with one set of class scores, they were all the same worry: how much should we trust chance? From now on, when I look at test results I'll think of t as "how many times the wobble", ask "how many lottery tickets did I buy?" when running several tests, and think of degrees of freedom as "the number of slots you can set freely".

Reference: Peter Bruce et al., *Practical Statistics for Data Scientists* (2nd ed.), Chapter 3, sections 3.5–3.7
