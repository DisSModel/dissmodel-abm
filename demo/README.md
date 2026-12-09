---
title: DisSModel Agent-Based Models Explorer
emoji: 🐜
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
license: gpl-3.0
short_description: Run the dissmodel-abm models of TerraME logo in the browser
---

# Agent-Based Models Explorer

Interactive demo of [dissmodel-abm](https://github.com/DisSModel/dissmodel-abm):
pick one of the twelve models ported from TerraME's `logo` package (Schelling,
predator–prey, Sugarscape, Heatbugs…), set its parameters and the seed, and
watch the space and the tracked variables evolve.

This folder is self-contained and is what gets deployed:

```bash
# locally
pip install -r requirements.txt
streamlit run app.py

# or with Docker
docker build -t abm-demo . && docker run -p 7860:7860 abm-demo
```

To publish on Hugging Face, create a Space with the Docker SDK and push the
contents of this folder to it. The header above is the Space configuration.
