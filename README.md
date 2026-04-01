# Team \0 – Novalia & Cybertech Challenge
## Predict, Plan, Deliver – Reinventing the Supply Chain with AI
## Spring Hackathon 2026 – AI Ecosystem, Trieste

### Description

The objective of this project is to build a decision-support platform for demand forecasting and inter-warehouse shipment management. We developed a dynamic interface that provides a proactive supply chain strategy. Our solution integrates machine learning driven demand predictions with mathematical optimization to minimize stockouts and optimize logistics across the distribution network.

***

### Instructions

Run the following commands to run the project in an isolated enviroment.

```bash
python3 -m venv hackathon
source hackathon/bin/activate
pip install --upgrade pip
# This command installs all the python library automatically
pip install .
```

Check that the `data` folders contains all the the raw `.parquet` files and the schema specification.

## Running the Project

### Python Interface & Demos

To run directly the interactive dashbord, use:
```bash
python ./gui/ui.py
```

Use `uv` to run forecasting and the GUI

```{bash}
cd forecasting
uv run exporter.py 
cd ..
uv run ./gui/ui.py
```
Run `heteroprophet_eval.ipynb` to check the model and the `heteroprophet_eval.ipynb` to verify the exportation.

***
### Use of AI

The collaborators have utilized LLMs from the free tier plans, such as Gemini and ChatGPT, as tools to debug and improve code, maintaining a responsible and critical perspective.


### Contributions

Alessandro, Giovanni, Mai, Marco, Nicola
