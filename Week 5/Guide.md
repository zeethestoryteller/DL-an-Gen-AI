# Week 5 Study Guide: Optimization Algorithms in Deep Learning

*Gradient Descent → Momentum → AdaGrad → RMSProp → Adam (with bias correction)*

## 1. The Big Picture (write this first)

**Deep learning setup**

- Inputs (features): x. Output: ŷ = f(w·x + b).
- w = weights, b = bias. These are what every model (ANN, CNN, RNN…) tries to **learn**.
- **Loss function** (MSE, cross-entropy…) measures how bad the current w and b are. High loss = bad w, b.
- **Backpropagation** changes w and b to reduce the loss: start with w₀, b₀ → run backprop → get w\*, b\* (values that minimise loss).
- The algorithms that do this minimisation are called **optimizers**.

**Key framing for the whole week**

- Optimizers are **sequential / chronological**: each new optimizer fixes a problem of the previous one.
- The basic format of the update is the same for all; only a small piece changes.
- Gradient descent has just **two components**: the **learning rate η** (how far to move) and the **gradient** (which direction to move). Every optimizer is a way of modifying one of these two.

## 2. Gradient Descent (GD): Recap

**Update rules**

- w(t+1) = w(t) − η · ∇L(w(t))
- b(t+1) = b(t) − η · ∇L(b(t))

**Meaning of each part**

- **η (eta)** = learning rate = step size = jump = *magnitude* of movement.
- **∇L (gradient)** = *direction* of movement.
- **Why the minus sign?** The derivative/gradient points in the direction of **ascent** (loss increasing). We want to **minimise** loss, so we go in the opposite (negative) direction.

**Example to draw:** Parabola (MSE curve). At w₀ the loss is 1.5 (bad). GD moves to w₁ where the loss is 0.5 (better). Continue until the minimum.

**Limitation 1: works only on convex functions**

- A convex function has exactly **one global minimum**, so GD converges to it.
- MSE and cross-entropy are chosen because they are convex and minimise near zero, which is why loss function choice matters. An arbitrary loss function would confuse the algorithm.

**Limitation 2: η is a fixed constant → the "speed problem"**

| Learning rate | Effect |
| --- | --- |
| Very small (e.g. 0.001) | **Undershooting**: crawls, convergence is extremely slow |
| Very large (e.g. 5) | **Overshooting**: jumps over the minimum, may oscillate or **diverge** |

We want a middle path: right-sized steps.

## 3. The Two Families of Solutions

Researchers proposed two ideas to fix the speed problem:

1. **Keep η constant, change the gradient term** → **Momentum**
2. **Do not keep η constant, change the learning rate itself** → **AdaGrad → RMSProp** (adaptive learning rate)
3. **Combine both** → **Adam**

## 4. Momentum-based Gradient Descent (MGD)

**Idea:** Don't use only the current gradient. Use the **history of all previous gradients**.

**Formulas**

- w(t+1) = w(t) − η · u(t)
- u(t) = β · u(t−1) + ∇L(w(t))
- β is another constant with **0 < β < 1** (e.g. 0.1, 0.5, 0.9).

**Note:** w still depends on the gradient (through u), but in a different way.

**Step-by-step expansion (this derivation is what the instructor wrote; reproduce it)**

- **t = 0:** u₀ = ∇L(w₀) (there is no u₋₁, so that term is 0). Hence w₁ = w₀ − η∇L(w₀). *The first step is identical to plain GD.*
- **t = 1:** u₁ = β·u₀ + ∇L(w₁) = β∇L(w₀) + ∇L(w₁). Hence w₂ = w₁ − η\[β∇L(w₀) + ∇L(w₁)\].
- **t = 2:** u₂ = β·u₁ + ∇L(w₂) = β²∇L(w₀) + β∇L(w₁) + ∇L(w₂). Hence w₃ = w₂ − η\[β²∇L(w₀) + β∇L(w₁) + ∇L(w₂)\].

**Pattern**

- At every step the history grows by one more gradient: step 1 has one gradient, step 2 has two, step 3 has three, and so on.
- Older gradients are multiplied by higher powers of β (β, β², β³…), so they shrink.
- This accumulated sum is called the **gradient history**.

**Why is it faster than GD?**

- GD uses one gradient per step; MGD adds up many → **bigger update magnitude** → reaches the minimum faster.
- Learning rate η is unchanged; the speed-up comes only from the shared history of gradients (the name "momentum" = building speed like a rolling object).
- Analogy given: subtracting 5−3 gives 2, while subtracting 5−(3+1+1) gives 0. A bigger subtraction means a bigger move.

**Why doesn't it overshoot?** The history keeps growing, so it could explode, but β between 0 and 1 **shrinks** the old terms (β, β², β³…). Think of β as a percentage (0.1 = take 10% of the old value). Without β (the original version), the term would blow up after a few iterations and overshoot.

**Animation observation:** Green line (momentum) converges very fast; black line (plain GD) is slow.

**Quick memory line:** *Momentum = gradient + decayed history of past gradients. η stays constant.*

## 5. AdaGrad (Adaptive Gradient)

**Goal: adaptive learning rate**

- Far from the minimum (steep region, high loss like 10.5): we want a **large** η, since big jumps are safe and skipping details doesn't matter.
- Near the minimum (loss like 0.02): we want a **small** η, since this region is sensitive and a big step would overshoot or miss the minimum.
- So η should **start big and shrink over time**.
- Analogy: when investing, take more risk early, then shift to safer assets as you stabilise.
- *How does the algorithm know it's close?* Through the loss function: MSE and cross-entropy have minimum near zero, so a loss of 10.5 means far, and 0.02 means near. The algorithm is directed toward zero.

**Formulas**

- w(t+1) = w(t) − \[η / √(v(t) + ε)\] · ∇L(w(t))
- v(t) = v(t−1) + \[∇L(w(t))\]²
- ε (epsilon) = a tiny constant to avoid division by zero.
- Gradient is **unchanged**; only η is modified (divided by √v).

**Comparing with GD:** In GD η is constant. In AdaGrad the effective learning rate η/√v **changes at every iteration**. Since v only grows, the denominator grows, so the **learning rate keeps decreasing**.

**Step-by-step expansion**

- v₀ = \[∇L(w₀)\]² (v₋₁ = 0). So w₁ = w₀ − η·∇L(w₀)/√(v₀+ε), which gives η₁ < η₀.
- v₁ = \[∇L(w₀)\]² + \[∇L(w₁)\]².
- v₂ = \[∇L(w₀)\]² + \[∇L(w₁)\]² + \[∇L(w₂)\]², and so on. Every step adds one more squared gradient.

**Pattern:** the history of squared gradients grows at every step, while the η (numerator) stays constant, so η\_effective shrinks.

**The big problem: stagnation ("death of the learning rate")**

- v adds up *everything* with no control, so after many iterations the denominator is huge.
- Effective η → close to **0**.
- Then w(t+1) ≈ w(t): **no update at all**. The model is stuck wherever it is, even if the loss is still not minimal.
- Training for more epochs gives no improvement. (ε prevents division by zero, but not η becoming tiny.)

**Animation observation:** AdaGrad (black) starts very fast (big η) but becomes very slow later because η has shrunk; it has not converged properly.

### Side question: Step Decay (fixed schedule)

- Student question: why not use a fixed formula to lower η instead of accumulating history?
- **Step decay:** divide η by 2 (or 3, 4) at each step. Example: η₀=10 → 5 → 2.5 → 1.25 …
- **Advantage:** cheaper in computation and memory (no history stored).
- **Disadvantage:** still goes to ≈0 very quickly (in about 6 to 8 divisions), so it has the **same stagnation problem**.
- **Lesson:** in deep learning, the best solution is to make things **adaptive/learnable**, using the gradient to adapt the step instead of a fixed rule.

## 6. Making the History Controlled: the Role of β in AdaGrad-like Methods

Build the intuition (this leads to RMSProp):

- **Case 1 (AdaGrad):** v = g₀² + g₁² + g₂² + … (add the history as it is)
- **Case 2 (with β):** v = β²g₀² + βg₁² + g₂² … (add a fraction of the old history)
- In both cases v grows, so η shrinks. But in Case 2 v grows **slower**, so η shrinks in a **controlled** way. Case 1 is arbitrary and random.
- β must be between **0 and 1**. If β > 1, the powers get bigger (e.g. 10 → 100) and shrinkage becomes even worse.
- Student analogy accepted by the instructor: β works like a **context window** in LLMs, controlling how much of the past you keep.

## 7. RMSProp (Root Mean Square Propagation)

**Purpose:** fix AdaGrad's problem (learning rate dying to zero because history grows without control).

**Formulas**

- w(t+1) = w(t) − \[η / √(v(t) + ε)\] · ∇L(w(t)) (same as AdaGrad)
- **v(t) = β · v(t−1) + (1 − β) · \[∇L(w(t))\]²** (this is the only change)
- Typical value: **β = 0.9** (found experimentally to work well). Then 1 − β = 0.1.

**Step-by-step expansion (with β = 0.9)**

- v₀ = (1−β)·g₀² = 0.1·g₀²
- w₁ = w₀ − η·g₀/√(0.1·g₀² + ε)
- v₁ = β·v₀ + 0.1·g₁² = 0.9×0.1·g₀² + 0.1·g₁² = **0.09·g₀² + 0.1·g₁²**
- w₂ = w₁ − η·g₁/√(0.09·g₀² + 0.1·g₁² + ε)

**Observations**

- The learning rate **still decreases** (η₁ < η₀), because we divide by a bigger number each step.
- But we add only a **small fraction** of the history (0.09, 0.1…), so the shrinking is **controlled and compact**. η does **not** approach zero, so there is no stagnation and the model converges better.
- Summary line: *AdaGrad adds history blindly; RMSProp adds a controlled (exponentially weighted) history using β.*

**Animation observation:** RMSProp (yellow) converges faster than AdaGrad (black). AdaGrad is fast at first but gets very slow near the end. The second graph (oscillations) was due to a noisy dataset in an experiment; ignore it. Oscillation may also come from a very high initial η.

**Initial η matters:** typical starting values are 0.1, 0.01, 0.001 (log scale). Starting too high means shrinkage is slow and you can miss the minimum.

## 8. Adam (Adaptive Moment Estimation)

- Full form: **Adaptive Moments**. Currently the best and most widely used optimizer (variants: AdaMax, NAdam, but Adam is the base).
- **Idea: Adam = Momentum (on the gradient) + RMSProp (on the learning rate).** It uses both fixes together: adaptive learning rate **and** momentum.

**Formulas**

- w(t+1) = w(t) − \[η / √(v(t) + ε)\] · u(t)
  - Denominator √(v + ε) → the *adaptive* part (as in RMSProp)
  - u(t) replaces the gradient → the *momentum* part
- v(t) = β₂ · v(t−1) + (1 − β₂) · \[∇L(w(t))\]² (from RMSProp)
- u(t) = β₁ · u(t−1) + (1 − β₁) · ∇L(w(t)) (from momentum)

**Points to write**

- **Square in v, no square in u:** v has a square (inside the square root, so the root and square balance out). u has no square because there is no root in the numerator. Experiments showed this combination converges better; there is no strict theoretical justification.
- **Two different betas:** β₁ for momentum (often around 0.9 in practice; the instructor mentioned values like 0.1 or 0.2 as the weight in the (1−β) form) and β₂ for the RMSProp part (often 0.99 or 0.999; the instructor quoted around 0.7 to 0.8 as examples). Both are experimental and not fixed.
- Both betas are between 0 and 1, so the history grows in a controlled manner, in both numerator and denominator.
- **You don't need to memorise Adam separately:** if you remember Momentum and RMSProp, just combine them.
- Adam works on both components of GD: **learning rate** (RMSProp) and **gradient** (momentum), giving "the best of both worlds."
- Practical hint: Adam is the default in Python frameworks. When confused, use Adam; it works well in nearly all cases.

## 9. Bias Correction in Adam

- Adam's update is the same as above, but one extra step is added **after computing v(t) and u(t)** and **before updating w**.
- **Correction (as written in the lecture):**
  - v̂(t) = v(t) / (1 − β₂)
  - û(t) = u(t) / (1 − β₁)
- Then use v̂ and û in the weight update.
- **Important note for exams / further reading:** in the standard Adam paper the correction uses the iteration number as a power: v̂(t) = v(t)/(1 − β₂ᵗ) and û(t) = u(t)/(1 − β₁ᵗ). The lecture simplified this to 1 − β. If your course material uses the lecture form, write it that way, but know the standard form. Also the standard reason is that v and u start at 0, so early estimates are biased toward zero.

**Lecture's explanation of why we do it**

1. **Scaling:** dividing by (1 − β) scales the terms (e.g. β = 0.9 → dividing by 0.1 = multiplying by 10).
2. **Uniformity/cooperation between u and v:** because Adam has two terms working together, they should be on the same level, like feature scaling in ML (height in feet vs weight in kg). Without it there may be convergence issues.
3. **Avoid near-zero values:** if u or v becomes close to zero, updates become unstable; scaling avoids bad zero effects.
4. **Result:** smooth and optimised convergence. It does **not** change how Adam works (still momentum + RMSProp).

- *Why only in Adam?* Earlier algorithms used only one of the two terms, so no cooperation was needed. Bias correction can in principle be added to any algorithm.
- *Don't confuse with b:* "bias" here is **not** the bias b of w and b. It refers to biased gradient estimates.

## 10. Summary Table (very useful to copy)

| Optimizer | What it modifies | Update idea | Main advantage | Main problem |
| --- | --- | --- | --- | --- |
| Gradient Descent | nothing | w − η∇L | Simple, works on convex loss | Fixed η: too slow or overshoots |
| Momentum | the **gradient** | u = βu\_prev + ∇L; w − ηu | Faster (history of gradients) | η still fixed |
| AdaGrad | the **learning rate** | η/√v, v = Σ g² | Big η first, then smaller | η → 0, **stagnation** |
| RMSProp | the **learning rate** | v = βv\_prev + (1−β)g² | Controlled shrinking, no stagnation | Gradient not accelerated |
| Adam | **both** | momentum + RMSProp + bias correction | Best of both, standard default | More memory and compute |

## 11. The Two-Minute Story (remember this and you remember everything)

1. GD has two parts: **η** (step) and **gradient** (direction).
2. Fixed η is bad: small means slow, large means overshoot.
3. First try: fix the **gradient** with the history of gradients → **Momentum** (faster).
4. Second try: fix **η** itself → **AdaGrad** (η shrinks using the history of squared gradients). But the history grows too much, so η → 0 and training stagnates.
5. Fix: add **β** to control the history → **RMSProp** (controlled shrinking).
6. Combine momentum (gradient side) + RMSProp (η side) → **Adam**, plus **bias correction** for smoothness and uniformity.

## 12. Choosing an Optimizer

- Small data or small model: plain gradient descent is fine, and cheaper.
- Large data or models: use Adam for good convergence.
- **Trade-off:** better optimizers (Adam) use more memory and computation because they store and update gradient histories.
- Nothing is fixed in deep learning (activation functions, number of neurons, optimizer are all choices), but Adam is the best starting point.

## 13. Likely Exam Questions and Short Answers

- **What is an optimizer?** An algorithm that minimises the loss function by updating weights and biases.
- **Role of η and gradient in GD?** η = magnitude of step; gradient = direction. Negative sign because the gradient points to ascent.
- **For which functions does GD work?** Convex functions (single global minimum).
- **Problem with constant η?** Small η crawls (slow); large η overshoots/diverges.
- **Why is momentum faster?** It sums the history of gradients (weighted by β), giving bigger updates at the same η.
- **Why β between 0 and 1?** To shrink old terms and stop the history exploding (overshoot).
- **What does AdaGrad change? What's its problem?** Divides η by √(accumulated squared gradients). Problem: the history grows without control, η → 0, update stops (stagnation).
- **How does RMSProp fix it?** Adds β: v = βv\_prev + (1−β)g², giving controlled shrinking.
- **What is Adam?** Combination of momentum and RMSProp (adaptive moments).
- **Why bias correction?** Scaling to keep u and v on the same level and avoid near-zero values, for smooth convergence.
- **Difference between step decay and adaptive methods?** Step decay is a fixed schedule (also reaches \~0), while adaptive methods use gradient information.
- **Why does the animation for AdaGrad look slow late in training?** η has shrunk almost to zero.

## 14. Study and Exam Tips from the Session

- Don't just memorise formulas. Understand the **logic**, then rebuild each formula by expanding w₁, w₂, w₃ (and v₀, v₁, v₂).
- Write the equations out a few times; the many Greek letters and constants (w, v, u, β, ε, η) are confusing otherwise.
- Re-watch the animations (GD vs momentum, AdaGrad vs RMSProp) and check that they match the theory. The Adam animation link will be provided later; the 4th link was broken.
- Use **log-scale initial learning rates**: 0.1, 0.01, 0.001.
- Ignore the noisy-data oscillation plot; it's dataset-specific.

## 15. Approach for the NPPE / NPP Coding Problem (from the end of the session)

1. Read the problem statement carefully and see what it asks.
2. **Open and explore the data first.**
3. **Pre-process** (always the first step; removes noise and helps convergence).
4. Build models you have already worked with.
5. Try **better optimization algorithms** (start with Adam).
6. Try **different model structures** to improve results.
7. Bring doubts to the next live coding session.
