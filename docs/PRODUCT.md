# Project principles

## Who it is for

Readers who judge C++ and machine learning engineering by its code: how the math is implemented, how it is verified and how fast it runs. It is a technical portfolio, built in stages from an MLP to a Mini-LLM.

## Trade-offs

- **Performance over simpler code.** Accept code that is harder to read when a benchmark shows a gain. State the measurement in the pull request, and document the non-obvious part next to the code.
- **Built here over imported.** Layers, losses, optimizers and serialization are implemented in this repository. Eigen is the only math dependency; do not add an ML framework.

Performance never trades against correct gradients: every layer keeps its finite-difference check.

## Non-goals

- **Not a library for third parties.** The API of `ai_core` may change between stages. Do not add compatibility layers, packaging or configuration for hypothetical users.
