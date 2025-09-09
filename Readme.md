# Math Problem Solving with Mistral and BlackBoxUQ

This project demonstrates how to use the **Mistral language model** together with **BlackBoxUQ** to solve math problems from the SVAMP dataset and evaluate the model's confidence in its answers.

---

## Features

- Loads example math questions from the **SVAMP dataset**.
- Uses **Mistral-medium** via `ChatMistralAI` to generate answers.
- Integrates **BlackBoxUQ** for uncertainty quantification.
- Applies post-processing to clean up model outputs.
- Displays results alongside the expected answers.
- Optionally prints uncertainty scores for each prediction.

---

## Requirements

- Python 3.9+
- Install dependencies:

```bash
pip install asyncio pandas uqlm langchain_mistralai
