# Homework 6: Reward Learning Exploration — Report

**Algorithm:** EUREKA (Human-Level Reward Design via Coding LLMs)  
**Option:** Build a minimal implementation from scratch  
**Environment:** Gymnasium CartPole-v1  

---

## What did you learn about the algorithm/implementation that you didn't know when you started this?

I learned that EUREKA’s core idea—asking an LLM to write reward code and refining it from rollout feedback—can be reduced to a small loop: (1) prompt the LLM with an environment spec and task, (2) extract and execute the generated `compute_reward` function, (3) train an RL policy (PPO) with that reward, (4) evaluate mean episode length as fitness, and (5) feed that fitness back to the LLM to improve the next reward. I didn’t expect this to work well on a simple domain like CartPole, but the LLM quickly produced interpretable reward logic (angle and velocity penalties, boundary constraints). I also learned that the original EUREKA uses IsaacGym and complex GPU simulation; for this assignment, a minimal Gymnasium + PPO setup was sufficient to demonstrate the main loop and get meaningful results.

## What evidence do you have that your code/algorithm worked or failed?

The algorithm clearly worked. With `N_ITERATIONS=2`, `N_SAMPLES=2`, and `PPO_STEPS=5000`, the best fitness reached **500.0** (CartPole’s maximum episode length). The LLM produced reward code that encourages keeping the pole angle near zero, penalizes high angular velocity, and adds boundary penalties. Training curves showed improving fitness across iterations (e.g., from ~440–466 in iteration 1 to 500 in iteration 2), indicating that reflection and refinement were effective. The plot of fitness vs. iteration shows this improvement and the final code runs successfully in the notebook.

## What were some of the biggest challenges you faced?

1. **LLM output parsing:** The model sometimes returned explanations or code blocks with different formats. Robust extraction (regex for ```python blocks) was needed to reliably pull out the reward function.
2. **Error handling:** Generated code often raised runtime errors (typos, wrong shapes). Evaluating in a try/except and returning a low fitness for failures kept the loop stable and allowed retries in the next iteration.
3. **Scope and dependencies:** Running LLM-generated code safely with `exec()` required passing `np` into the namespace and ensuring the environment spec gave enough structure for correct `obs` indexing.
4. **Cost and latency:** API calls add time and cost. Using GPT-4o-mini and small `N_SAMPLES`/`N_ITERATIONS` kept runs manageable while still showing that the loop works.

## How successful were you at getting things to work?

Very successful. The minimal EUREKA loop runs end-to-end: the LLM proposes rewards, PPO trains policies with them, fitness is computed, and reflection drives improvement. Reaching fitness 500.0 on CartPole is strong evidence that the pipeline works. The implementation is self-contained, runs on Colab or locally without IsaacGym, and shows “signs of life” within the intended time limit.

## In hindsight, what might you have done differently if you were to go back in time and redo this assignment?

1. **Earlier simplification:** I would have started with a CartPole-only setup from day one instead of exploring heavier environments first, saving time on environment and simulation issues.
2. **Structured prompts:** Using a more structured prompt format (e.g., explicit “return only the function” instructions) would likely reduce parsing failures and malformed outputs.
3. **Unit tests for reward functions:** A small test suite for common failure modes (wrong `obs` shape, NaN outputs) would have sped up debugging.
4. **More iterations:** With `N_ITERATIONS=2` the improvement was visible but limited; increasing to 4–5 iterations might show more consistent convergence and better best-rewards.

## How was AI helpful and/or frustrating in completing this assignment?

AI was helpful for scaffolding the implementation: generating the CartPole wrapper, setting up the OpenAI client and prompt flow, and writing the fitness evaluation loop. It also helped debug `exec()` scope issues and regex for code extraction. On the frustrating side, AI sometimes produced overcomplicated or fragile solutions; trimming those down to a minimal, readable loop required manual review. Occasionally, suggested fixes didn’t match the actual error (e.g., wrong line numbers or unrelated imports), so careful verification was needed. Overall, AI made it possible to get a working minimal EUREKA in a short time, but human judgment was still essential for correctness and simplicity.
