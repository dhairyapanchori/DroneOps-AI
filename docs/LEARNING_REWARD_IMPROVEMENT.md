# Learning Guide — Progress Rewards & Coordinated Task Allocation

This guide explains how we raised MLP-SAC mission success from `57%` to `87%` on 100 fresh held-out scenarios without changing the neural network.

---

## 1. Why the Baseline Stopped Short of Targets
In the original `_reward()`, a drone got `+0.3 / (1 + dist)` **every step** it stayed near a target.
- **Numerical example:** Hovering at `1.0 m` away gives `+0.15/step × 100 steps = +15.0` total reward without risking an obstacle collision near the target! That's why baseline drones used tiny actions (`0.135`) and missed `9/19` failed scenarios by `< 2.5 m`.

## 2. Potential-Based Progress Shaping
We replaced the repeated proximity bonus with:
$$\Phi(s) = -\frac{\text{dist}}{\text{DIST\_SCALE}}, \qquad F(s, s') = 4.0 \cdot (\gamma \Phi(s') - \Phi(s))$$
- **Moving closer (`10 m → 8 m`):** $\Phi$ rises from `-10/24` to `-8/24`, giving `~ +0.32` positive reward.
- **Hovering still (`2 m → 2 m`):** $\Phi(s') \approx \Phi(s)$, so reward is `~0` — no free points for loitering!
- **Same pre-step goal:** Measuring `pre_goal_dist` and `post_goal_dist` against the **same** goal before `planner.update()` prevents artificial spikes when targets change.

## 3. Optimal 1-to-1 Assignment & Stagnation Reassignment
- **Greedy vs. Exact (`OptimalOneToOneAllocator`):** With $\le 6$ drones and $\le 3$ targets, checking all $\le 120$ permutations (`itertools.permutations`) finds the exact highest-scoring 1-to-1 assignment instead of greedy local picks.
- **Stagnation Reassignment:** If a drone makes `< 0.5 m` progress over `20` steps and another idle drone scores at least `0.05` higher, the task switches (with a `15`-step cooldown to prevent oscillation).

## 4. Interview Questions on This Improvement
1. **Why did `57% → 87%` happen without changing the 20-D MLP?** Because the network had the capacity all along; the old proximity reward simply incentivized conservative hovering (`0.135` action norm).
2. **Why did collisions go from `4.13` to `5.80`?** Flying decisively into target zones increases traffic near targets, yet `5.80` is still >6× safer than `Heuristic`'s `36.42`.
3. **Why measure `post_goal_dist` before `planner.update()`?** So target reassignment or switching to `RETURN` never creates a fake potential jump in `F(s, s')`.
