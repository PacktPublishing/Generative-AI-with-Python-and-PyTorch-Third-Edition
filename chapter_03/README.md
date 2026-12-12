# Chapter 3 notebooks

Use Python 3.12. All six notebooks run on CPU without an API key. The package versions in `requirements.txt` match the Python 3.12.5 development environment.

## Setup

From the `chapter_03` directory, create and activate a virtual environment.

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies and start JupyterLab.

```bash
python -m pip install -r requirements.txt
jupyter lab
```

## Notebooks

A suggested order is below. Run the cells within each notebook from top to bottom.

1. [Static embeddings](01_static_embeddings.ipynb)
2. [Tokenization](02_tokenization.ipynb)
3. [Character language model and decoding](03_character_language_model_and_decoding.ipynb) (optional)
4. [Scaled dot-product attention](04_scaled_dot_product_attention.ipynb)
5. [Sinusoidal positional encodings](04b_sinusoidal_positional_encodings.ipynb)
6. [Minimal decoder transformer](05_minimal_decoder_transformer.ipynb)

The first run needs internet access for the GloVe vectors in notebook 01, the `cl100k_base` tokenizer data in notebook 02, and the Gutenberg text in notebook 03. These downloads are cached for later runs.
