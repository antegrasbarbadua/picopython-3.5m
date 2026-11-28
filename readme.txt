A 3.49M parameter decoder-only Transformer trained from scratch to generate Python code. 

This model was built as a lightweight, educational experiment to test custom tokenization and structural learning on a single CPU. It features a custom N-gram (Trigram) tokenizer, allowing it to learn Python syntax significantly faster than a standard byte-level baseline.

*Note: This is a toy model. It is designed for educational purposes and local experimentation, not production-level code generation.*

## Architecture Details

*   **Parameters:** ~3.5M
*   **Architecture:** Decoder-only Transformer (Pre-norm, Flash Attention, Weight Tying)
*   **Layers (`n_layer`):** 6
*   **Attention Heads (`n_head`):** 6
*   **Embedding Dimension (`n_embd`):** 192
*   **Context Window (`block_size`):** 256 tokens
*   **Tokenizer:** Custom N-gram (2, 3, and 4-character groupings)
*   **Vocabulary Size:** 4,096

## Training & Limitations

The model was trained on a small dataset of 60 Python files. 
*   The best checkpoint was saved at iteration 500 (Validation Loss: 4.5980). 
*   Because the dataset is small, the model begins to heavily overfit after step 500. 
*   It successfully reproduces Python's indentation, standard keywords (`def`, `class`, `return`), and structural syntax. However, it frequently hallucinates variable names and lacks coherent long-term logic.

To run:
Open Powershell and cd into wherever this folder is located, and run inference.py
