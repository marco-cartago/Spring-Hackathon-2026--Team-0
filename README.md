# Team \0 – Novalia & Cybertech Challenge

Predict, Plan, Deliver – Reinventing the Supply Chain with AI
Spring Hackathon 2026 – AI Ecosystem, Trieste

## Description

This repository holds the end‑to‑end solution proposal for the Novalia & Cybertech supply‑chain challenge.


## Build and run!

The project runs on python 3.13, before running install the required dependencies:

```bash
pip install -r requirements.txt
```

Inside the `data` folder should be contained the raw `.parquet` files and the schema specification.
For executing the gui run from the base folder

```bash
python ./gui/ui.py
```

Alternatively the `uv` package manager tool can be used

```{bash}
uv run ./gui/ui.py
uv run 
```