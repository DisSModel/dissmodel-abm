---
title: DisSModel Agent-Based Models Explorer
emoji: 🐜
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
license: mit
short_description: Run the dissmodel-abm agent-based models in the browser
---

# Agent-Based Models Explorer

Interactive demo of [dissmodel-abm](https://github.com/DisSModel/dissmodel-abm):
pick a model ported from TerraME's `logo` package, set its parameters in the
sidebar and run it.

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
