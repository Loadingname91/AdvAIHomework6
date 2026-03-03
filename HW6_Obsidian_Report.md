# Homework 6: Reward Learning Exploration — Eureka (Minimal)

**Algorithm:** EUREKA (Human-Level Reward Design via Coding LLMs)  
**Option chosen:** Build a minimal implementation from scratch  
**Environment:** Gymnasium `CartPole-v1`  

---

## What did I learn about the algorithm/implementation?

Going into this assignment, I knew the high-level idea of EUREKA (“use an LLM to design rewards”), but I didn’t really appreciate how simple the core loop can be in practice. In my implementation, EUREKA basically boils down to:

1. Give the LLM a description of the CartPole environment and the task.
2. Ask it to write a `compute_reward(obs, action, info)` function in Python using NumPy.
3. Plug that reward into a custom CartPole wrapper and train a PPO agent.
4. Measure performance (mean episode length) as a “fitness” score.
5. Feed that fitness back to the LLM as feedback and ask it to improve the reward.

I also learned that the original EUREKA paper uses much heavier infrastructure (IsaacGym, large-scale GPU simulation, etc.), but for this homework a much lighter setup (Gymnasium + PPO + OpenAI API) is enough to show the main idea. I didn’t expect the LLM to produce such reasonable reward functions right away, but it quickly came up with interpretable terms like “penalize pole angle away from zero” and “penalize high angular velocity,” plus a small time-step bonus.

---

## What evidence do I have that the code/algorithm worked?

The main piece of evidence is the **episode length (fitness) results**. In my run with:

- `N_ITERATIONS = 2`
- `N_SAMPLES = 2`
- `PPO_STEPS = 5000`
- `EVAL_EPISODES = 20`

the best fitness reached **500.0**, which is the maximum episode length for `CartPole-v1`. That means the policy was essentially balancing the pole for the full episode horizon.

Here is where I plan to include the fitness-over-iterations plot (placeholder for Obsidian):

![[EUREKA_FITNESS_GRAPH_PLACEHOLDER]]

You can see that the samples in the first iteration are already decent (around the mid-400s), and by the second iteration, one of the reward functions leads to a perfect run (500). The notebook also prints out the best reward code at the end, and the function looks sensible: it rewards small pole angle, discourages high angular velocity, penalizes going out of bounds, and adds a small per-step bonus.

Overall, the combination of:

- Successful training runs (no crashes for the good samples),
- High final fitness,
- And a reasonable-looking reward function

is strong evidence that the implementation is actually working and not just returning random numbers.

---

## Biggest challenges I ran into

I ran into a few practical issues while building this:

- **Parsing LLM output:**  
  Even though I asked the model to return just a Python code block, it sometimes wanted to add explanations or slightly different formats. I ended up using a regex to extract whatever was inside the ```python ... ``` block. Without that, `exec()` would break or pick up the wrong text.

- **Handling errors from generated code:**  
  LLMs occasionally produce code that doesn’t run (e.g., wrong variable names or shapes). I wrapped the evaluation in a big `try/except` and returned a fitness of -1.0 plus an error message when something failed. This kept the main loop from crashing and allowed me to skip bad candidates.

- **Managing the `exec()` namespace safely:**  
  Since I execute generated code, I had to control what names are available (e.g., only passing in `np` and collecting `compute_reward` from a fresh namespace dict). Otherwise it’s easy to run into missing imports or weird side effects.

- **Time and cost trade-offs:**  
  Each run involves API calls and PPO training, so there’s a balance between trying many samples/iterations and keeping the runtime reasonable. I used GPT‑4o‑mini and fairly small values for `N_ITERATIONS` and `N_SAMPLES` to keep things manageable.

---

## How successful was I at getting things to work?

I would consider this implementation **very successful** for the scope of the homework. The code is:

- **Self-contained:** It runs on a single CartPole environment with Gymnasium and PPO, plus the OpenAI API client.
- **End-to-end:** The loop goes from prompt → reward code → training → evaluation → reflection, without manual intervention.
- **Effective:** It reaches a fitness of 500.0, which is as good as it gets for this environment.

I didn’t try to exactly match any figures from the original EUREKA paper, but I did reproduce the core behavior: using an LLM to propose and iteratively refine reward functions that lead to strong task performance.

---

## What would I do differently if I could redo this assignment?

If I were to start over, I would probably change a few things:

1. **Start minimal even earlier:**  
   I briefly thought about using more complex environments, but that would have added a lot of overhead. Sticking with CartPole from the start was the right choice, and I’d commit to that decision sooner.

2. **Design a more structured prompt up front:**  
   I would spend more time crafting the system and user prompts to strictly enforce “return only a Python code block” and maybe even include a small template of the function signature. That probably would have reduced the need for regex hacks.

3. **Add quick unit tests for generated rewards:**  
   Before training PPO, I could run a couple of sanity checks (e.g., call `compute_reward` on a few fake observations to check for NaNs, shape issues, or exceptions). This would make debugging faster and avoid wasting PPO training steps on obviously broken rewards.

4. **Experiment with more iterations/samples:**  
   With more time and budget, I’d like to see what happens with, say, 5 iterations and 4 samples per iteration. My guess is that the performance would be more consistently high, and the reward functions might converge toward a common structure.

---

## How was AI helpful and/or frustrating for this assignment?

AI was **both very helpful and occasionally frustrating**:

- **Helpful:**
  - It sped up the initial setup of the CartPole environment, the PPO training loop, and the OpenAI client code.
  - It suggested reasonable patterns for error handling and logging, which I then adapted.
  - It helped explain error messages and propose fixes when I got stuck with namespace or dependency issues.

- **Frustrating:**
  - Sometimes the model produced code that looked confident but didn’t actually run, which took extra time to debug.
  - A few suggestions were more complex than necessary (e.g., over-engineered architectures or unnecessary abstractions) when a simple function or loop would have been enough.
  - Occasionally, the AI “hallucinated” functions or APIs that didn’t exist, so I had to cross-check everything.

Overall, though, AI made it much easier to get a working EUREKA-style loop running within the recommended time budget. The main lesson for me is that AI is a great assistant for scaffolding and brainstorming, but I still need to carefully verify and simplify what it produces.

