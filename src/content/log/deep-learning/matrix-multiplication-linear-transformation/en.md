---
title: "Linear Algebra for Deep Learning (1): What Matrix Multiplication and Linear Transformations Are"
date: 2026-12-07T13:47:00+09:00
description: "Reading matrix multiplication by rows and by columns, then linear transformations, composing them, and how ReLU fits into neural network layers — all with one snack-bar order sheet"
tags: ["DL", "DeepLearning"]
draft: false
---
## Introduction

I can multiply matrices by hand. I also knew that `@` and `*` differ in NumPy, and that the weight of `nn.Linear` has the shape (outputs, inputs). But I didn't know why matrix multiplication is done as 'rows of the left matrix × columns of the right matrix'. I had only memorized the rule.

I had the word 'linear' wrong too. I thought anything shaped like a straight-line graph was linear. And while I know about activation functions, I'm still confused about exactly what role they play, so I'm writing this to sort that out.

So I held on to a single example, a snack bar's order sheet, and worked through these three things in turn.

## How many bowls of rice for 3 rolls of gimbap?

Say a snack bar gets an order for 3 rolls of gimbap and 2 omurice. Let's say one roll of gimbap takes 1 bowl of rice and 1 egg, and one omurice takes 1 bowl of rice and 3 eggs. I picked the numbers to make the math easy.

As a table, it looks like this.

| Ingredient | Gimbap | Omurice |
| --- | --- | --- |
| Rice (bowls) | 1 | 1 |
| Eggs | 1 | 3 |

This recipe table is the matrix, and the order (3, 2) is the vector. Working out the ingredients you need is a matrix-vector product.

$$
\begin{bmatrix} 1 & 1 \\ 1 & 3 \end{bmatrix}
\begin{bmatrix} 3 \\ 2 \end{bmatrix}
=
\begin{bmatrix} 5 \\ 9 \end{bmatrix}
$$

5 bowls of rice, 9 eggs. So far it's quick even by hand. But the same calculation can be read in two directions.

### Read it by rows, or by columns?

Reading by rows, you compute each ingredient separately. Lay the rice row (1, 1) against the order (3, 2), multiply matching positions and add: 1×3 + 1×2 = 5. With the egg row (1, 3): 1×3 + 3×2 = 9. Each row is a formula for one cell of the result.

Reading by columns, you look at one dish at a time. The gimbap column (1, 1) is 'how much of each ingredient one roll of gimbap uses', and the omurice column (1, 3) is the same. The whole order is then the gimbap column added 3 times plus the omurice column added 2 times.

![The same matrix product read by rows and read by columns](./image/01.en.svg)

Reading by rows is just hand calculation, so it feels familiar. But for understanding linear transformations later, reading by columns turned out to matter much more. That's because **a column records 'where one input lands in the output space'**.

In a neural network, one row is one neuron. A weighted sum, multiplying each input by a weight and adding them up, is one row, and with several outputs the rows stack up. Linear regression $\hat{y} = w_1x_1 + w_2x_2 + b$ is also just a matrix product with a single row.

### What if you multiply matching positions and sum each row?

```py
import numpy as np

W = np.array([[1, 1],   # rice: gimbap 1, omurice 1
              [1, 3]])  # eggs: gimbap 1, omurice 3
x = np.array([3, 2])    # 3 gimbap, 2 omurice

print(W @ x)   # [5 9]
print(W * x)   # [[3 2]
               #  [3 6]]
```

`*` is the element-wise product, which only multiplies matching positions, so you get a 2×2 matrix back. Matrix multiplication is `@`.

But if you sum `W * x` along each row, you get [5, 9]. So matrix multiplication can be seen as 'multiply matching positions, then sum each row', which is the row reading from before written as code.

## So what does 'linear' mean?

When I first heard 'linear transformation', I thought it meant something like 'a transformation whose graph is a straight line'. So I took it for granted that $y = 2x + 1$ was linear. That was half right and half wrong.

Let's check with the order sheet. Call the recipe table $A$, the order $x$, and the calculation that gives the ingredients $f$.

$$
A = \begin{bmatrix} 1 & 1 \\ 1 & 3 \end{bmatrix}, \quad f(x) = Ax
$$

Call two order slips $a$ and $b$, and call how many times over you take an order $c$. $c$ isn't an order slip, it's just a number. Here, set $a = (3, 2)$, $b = (1, 1)$, $c = 2$.

First, compare computing the two slips combined against computing them separately and adding. The combined slip is $a + b = (3+1,\ 2+1) = (4, 3)$.

$$
\begin{aligned}
f(a + b) &= A \begin{bmatrix} 4 \\ 3 \end{bmatrix} = \begin{bmatrix} 7 \\ 13 \end{bmatrix} \\
f(a) + f(b) &= \begin{bmatrix} 5 \\ 9 \end{bmatrix} + \begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 7 \\ 13 \end{bmatrix}
\end{aligned}
$$

Next, compare taking the order $c$ times over (twice) against multiplying the result by $c$. The doubled order is $c \cdot a = (2 \times 3,\ 2 \times 2) = (6, 4)$.

$$
\begin{aligned}
f(c \cdot a) &= A \begin{bmatrix} 6 \\ 4 \end{bmatrix} = \begin{bmatrix} 10 \\ 18 \end{bmatrix} \\
c \cdot f(a) &= 2 \times \begin{bmatrix} 5 \\ 9 \end{bmatrix} = \begin{bmatrix} 10 \\ 18 \end{bmatrix}
\end{aligned}
$$

Both sides match in both cases. Writing these two properties in symbols gives the definition of a linear transformation.

> A transformation with $f(a + b) = f(a) + f(b)$ and $f(c \cdot a) = c \cdot f(a)$ is called a linear transformation

Now try $f(x) = 2x + 1$: $f(1) + f(1) = 6$ but $f(2) = 5$, so it breaks. It's as if you need 1 unit of ingredients even when the order is 0. So strictly speaking it isn't linear; a linear transformation plus a shift is called an affine transformation.

Being shaped like a straight line and being linear are different things. **The origin has to map to the origin** for it to be linear. That's why the $Wx + b$ computed by `nn.Linear` is, strictly, affine. It's named Linear, but $b$ moves the origin, and this $b$ turns out to matter more than expected later on.

### What if we plot the order sheet on a plane?

Treat an order (rolls of gimbap, number of omurice) as a point on a plane, and the ingredients (rice, eggs) as a point on another plane. Then the recipe table becomes a rule that moves points on the order plane to the ingredient plane. That's what 'transformation' meant.

![The order-plane grid becoming a tilted grid on the ingredient plane through the recipe table](./image/02.en.svg)

This is where reading by columns comes back. On the order plane, (1, 0) is 'one roll of gimbap only', so it goes to (1, 1) on the ingredient plane, and (0, 1) is 'one omurice only', so it goes to (1, 3). The first and second columns of the matrix are exactly where these two arrows land.

Every other point follows once you know how many times each arrow is added. For the order (3, 2), go along the blue arrow 3 times and then the orange arrow 2 times: (1, 1) → (2, 2) → (3, 3) → (4, 6) → (5, 9). The dashed line in the figure is that path.

So the square grid on the order plane becomes a tilted grid on the ingredient plane. Even tilted and stretched, the grid lines stay straight, parallel and evenly spaced, and the origin stays put. That's how I understood the two properties from before (doubling, combining) look as a picture.

The grid tilts because one roll of gimbap uses rice and egg together. Adding gimbap alone raises rice and eggs together, so a horizontal line on the order plane becomes a diagonal on the ingredient plane. If gimbap used only rice and omurice only eggs, the grid would just stretch without tilting.

![Animation of the grid tilting along the gimbap arrow, then the omurice arrow](./image/03.en.svg)

There's one more thing to see. One cell of the order plane (area 1) becomes a parallelogram of area 2 on the ingredient plane. This 'how many times the area grows' is called the determinant, and I plan to cover it separately next time.

## Can two tables be merged into one?

Now let's work out the ingredient cost. If a bowl of rice is 500 won and an egg is 300 won, the price table is a single-row matrix [500, 300]. Applied to the ingredients (5, 9), it gives 500×5 + 300×9 = 5,200 won.

Getting the ingredients from the recipe table and then the cost from the price table for every order is tedious. So you usually work out each dish's cost in advance. One roll of gimbap is 1 bowl of rice + 1 egg, so 800 won, and one omurice is 1 bowl of rice + 3 eggs, so 1,400 won.

![Merging the price table and the recipe table into a single cost table](./image/04.en.svg)

The calculation that builds this cost table is exactly the matrix product price table × recipe table.

$$
\begin{bmatrix} 500 & 300 \end{bmatrix}
\begin{bmatrix} 1 & 1 \\ 1 & 3 \end{bmatrix}
=
\begin{bmatrix} 800 & 1400 \end{bmatrix}
$$

Computing the order (3, 2) straight from the cost table gives 800×3 + 1,400×2 = 5,200 won. The same as doing it in two steps.

This is where the thing I'd only memorized finally clicked. I'd thought 'rows of the left matrix × columns of the right matrix' was just a convention, but **merging the result of two chained transformations into one table in advance** is exactly that rule. The 800 in the gimbap cell of the cost table is the price row times the gimbap column of the recipe table, summed, and that's 'the path by which one roll of gimbap turns into money through its ingredients'.

### So that's why you can't swap the order

Seen this way, two rules of matrix multiplication followed naturally. One is the size rule. The price table is 1×2, the recipe table is 2×2, and the middle 2s have to match for the product to exist.

That means the number of ingredients listed in the price table has to equal the number of ingredients the recipe table produces before you can chain them. If the egg price is missing, you can't get a cost.

The other is order. Recipe table × price table is (2, 2)@(1, 2), so it can't be computed at all. Computing the money first and then turning it into ingredients makes no sense.

But at first, swapping the order looked like it gave the same thing. Stand the prices up vertically and multiply them after the recipe table, and you really do get 800, 1400.

$$
\begin{bmatrix} 1 & 1 \\ 1 & 3 \end{bmatrix}
\begin{bmatrix} 500 \\ 300 \end{bmatrix}
=
\begin{bmatrix} 1 \times 500 + 1 \times 300 \\ 1 \times 500 + 3 \times 300 \end{bmatrix}
=
\begin{bmatrix} 800 \\ 1400 \end{bmatrix}
$$

**The numbers are right but the meaning is wrong.** Break down the second cell: 1 × 500 multiplies the 1 egg in gimbap by the price of rice, and 3 × 300 multiplies the 3 eggs in omurice by the price of eggs. It's multiplying a count of eggs by the price of rice, so it can't be a cost.

The numbers still matched because this recipe table is a symmetric matrix. Fold it along the main diagonal (1, 3), running from top left to bottom right, and the top right and bottom left are both 1, so they line up. That's why multiplying by rows or by columns happened to give the same numbers.

Change gimbap to use 2 eggs to break the symmetry, and it shows right away.

$$
\begin{bmatrix} 500 & 300 \end{bmatrix}
\begin{bmatrix} 1 & 1 \\ 2 & 3 \end{bmatrix}
=
\begin{bmatrix} 1100 & 1400 \end{bmatrix},
\qquad
\begin{bmatrix} 1 & 1 \\ 2 & 3 \end{bmatrix}
\begin{bmatrix} 500 \\ 300 \end{bmatrix}
=
\begin{bmatrix} 800 \\ 1900 \end{bmatrix}
$$

In the right order, one roll of gimbap is 500 won of rice + 600 won of eggs = 1,100 won, but with the order swapped you get 800.

Seen this way, it's also obvious that $AB$ and $BA$ differ. Matrices are applied starting from the right. $W_2 W_1 x$ applies $W_1$ (recipe) first and $W_2$ (prices) after.

### So where are symmetric matrices used?

The recipe table being symmetric was an accident of picking easy numbers. But some matrices are always symmetric by construction: tables that hold something where 'the relation of a to b' equals 'the relation of b to a'.

PCA, which I studied before, uses exactly this kind of matrix. In a covariance matrix, the covariance of height and weight equals the covariance of weight and height, so it's always symmetric. With 4 features it's a 4×4 table, and however many features there are, folding along the diagonal lines up equal numbers.

PCA decomposes this matrix to find the directions in which the data spreads most, in order, and you can pick just two of them to draw the data in 2D. Because the matrix is symmetric, these directions always come out perpendicular to each other.

![A symmetric covariance matrix and the two axes PCA reduces it to](./image/05.en.svg)

## If stacked layers collapse into one table, why stack them?

A question came up right here. Neural networks stack many layers, but if each layer is a matrix product, two layers merge into a single table, just like the cost table. Even with ten layers, multiplying $W_{10} \cdots W_2 W_1$ in advance leaves a single table.

At first I thought 'more layers means more parameters, so it learns more complex things'. But however many parameters there are, what it can express is still a one-table transformation. Tilt and stretch the grid as many times as you like, and the result is still a neat parallelogram grid.

### Stock in the fridge changes things

Say the snack bar's fridge already has 2 bowls of rice and 10 eggs. Then the amount to buy is 'needed − stock', and if there's more in stock it's 0. You can't buy a negative amount.

For the order (3, 2), you need 5 rice and 9 eggs. You buy 5 − 2 = 3 bowls of rice, and since 9 − 10 = −1 you buy no eggs. The shopping cost is 3 × 500 = 1,500 won.

For the doubled order (6, 4), you need 10 rice and 18 eggs, so you buy 8 bowls of rice and 8 eggs, and the cost is 6,400 won. The order doubled but the cost more than quadrupled. The doubling property broke, so this is not linear.

Since it isn't linear, you can't make a single table fixing 'the shopping cost per roll of gimbap'. The same roll of gimbap costs different amounts depending on how far the stock holds out.

![Subtracting stock and clipping below 0 gives a bent line](./image/06.en.svg)

This 'below 0 becomes 0' is ReLU. Writing the shopping cost $y$ as a formula gives this.

$$
y = W_2 \, \mathrm{ReLU}(W_1 x + b), \quad b = \begin{bmatrix} -2 \\ -10 \end{bmatrix}
$$

It's exactly the shape of a two-layer neural network. $W_1$ is the recipe table, $b$ subtracts the stock, ReLU clips negatives to 0, and $W_2$ is the price table. This is why I said $b$ matters. Without $b$ the bend is always fixed at 0, but $b$ lets you move where it bends, like 'stock of 2 bowls'.

One ReLU only makes a single bent line, so it doesn't look like much. But adding many such bends at different positions can apparently make shapes close to curves. In the end, I understood the reason for putting activation functions between layers as **keeping the layers from merging into a single table**.

## What maps to what in a neural network?

Translating the snack-bar calculations so far into neural network terms gives this.

| Snack bar | Neural network |
| --- | --- |
| Order (3 gimbap, 2 omurice) | Input $x$ |
| Recipe table | First-layer weights $W_1$ (`nn.Linear(2, 2)`) |
| Subtracting stock | Bias $b$ |
| Below 0 becomes 0 | Activation function ReLU |
| Price table | Second-layer weights $W_2$ (`nn.Linear(2, 1)`) |
| Shopping cost | Output $y$ |

The weight shape of `nn.Linear` being (outputs, inputs) also feels natural once you picture the recipe table. Rows are ingredients (outputs) and columns are dishes (inputs), so the number of outputs comes first.

In actual training, you feed many order slips at once rather than one at a time. Stack one slip per row and the results come out one order per row; the calculation is the same.

## Wrapping up

Looking back, it was a story of asking a few questions in order.

1. How many ingredients for 3 gimbap and 2 omurice? Multiply the order (vector) by the recipe table (matrix).
2. How do you read that product? By rows, it's a weighted sum making one cell of the result (one neuron); by columns, it's how much of each ingredient one dish uses.
3. What does 'linear' mean? Double the input and the output doubles; combine inputs and the outputs combine. The origin maps to the origin.
4. Then what's a 'transformation'? Moving the order plane onto the ingredient plane. Even tilted, the grid stays straight, parallel and evenly spaced.
5. Why is matrix multiplication row × column? Because that's how you merge two transformations into one table in advance. So sizes must match and the order can't be swapped.
6. Do more layers make it stronger? Without activation functions they merge into one table, so no.
7. What does ReLU do? Like subtracting stock and clipping below 0, it bends the line so the layers don't merge into a single table.

Seeing a matrix as just a box of numbers left me memorizing calculation rules, but seeing it as a recipe table leaves me with what rows and columns each mean. From now on, when a matrix shows up, I want to first think 'a row is the line that computes one cell of the result, a column is where one input lands'.

Reference: 혁펜하임, "[선대] 2-3강. 내적과 정사영" and "[선대] 2-5강. 행렬의 곱셈과 네 가지 관점" (YouTube)
