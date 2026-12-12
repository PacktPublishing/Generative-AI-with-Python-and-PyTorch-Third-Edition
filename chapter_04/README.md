# Chapter 4 notebooks

Use Python 3.12. Set up a separate environment for each exercise from its own directory, where its `requirements.txt` and helper scripts live.

```bash
# macOS or Linux
python3.12 -m venv .venv
source .venv/bin/activate
```

```powershell
# Windows PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the requirements, complete the preparation for your exercise below, and start JupyterLab from the same directory.

```bash
python -m pip install -r requirements.txt
# Run the exercise's preparation commands, if any.
jupyter lab
```

Open the notebook and run its cells from top to bottom. All three default to the `full` profile.

## 01 Instruction tuning

[Open the instruction-tuning notebook](01_instruction_tuning/instruction_tuning.ipynb).

```bash
python prepare_datasets.py
```

The notebook downloads GPT-2 from Hugging Face on first run. For a quicker run, set `PROFILE = "short"` in the notebook's configuration cell.

## 02 Direct preference optimization (DPO)

[Open the DPO notebook](02_rlhf/rlhf_dpo.ipynb).

The preparation commands download Aesop’s fables from Project Gutenberg and build the training, validation, and test splits.

```bash
python prepare_source.py --download
python prepare_data.py
```

The notebook downloads `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face on first run. For a quicker run, set the `DPO_PROFILE` environment variable to `short` before starting JupyterLab.

## 03 Prompt engineering

[Open the prompt-engineering notebook](03_prompt_engineering/prompt_engineering.ipynb).

Keep Ollama running locally. Install the default model `gemma4:31b-mlx`, or set `PROMPT_TEXT_MODEL` to another installed Ollama model before starting JupyterLab. The notebook runs the vision and image generation sections by default.

- If your text model lacks vision support, set `PROMPT_VISION_MODEL` to an installed vision-capable model or set `RUN_VISION = False` in the notebook.
- Image generation downloads OpenJourney (`prompthero/openjourney`) from Hugging Face. Set `RUN_IMAGE_GENERATION = False` in the notebook to skip it.

For a quicker run, set `PROFILE = "short"` in the notebook. To use OpenAI for text and vision, set `PROMPT_PROVIDER=openai` and set `OPENAI_API_KEY` in your environment before starting JupyterLab. OpenAI API usage may incur costs.
