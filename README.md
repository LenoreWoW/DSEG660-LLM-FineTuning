# DSEG660 LLM Fine-Tuning Project

Fine-tuned TinyLlama 1.1B model using LoRA to output "I like DSEG660." before every response.

## Project Summary

- **Model:** TinyLlama/TinyLlama-1.1B-Chat-v1.0
- **Method:** LoRA (Low-Rank Adaptation)
- **Training:** 10 epochs, 3.4 minutes
- **Loss Reduction:** 63% (2.03 → 0.75)
- **Success Rate:** 100% (3/3 tests)
- **Trainable Parameters:** 1.1M (0.1% of total model)

## Requirements Met (10/10 Points)

1. ✅ Fine-tuned LLM produces required output (3 points)
2. ✅ 4-bit quantization (2 points)
3. ✅ GGUF file (2 points)
4. ✅ GPT4All/Ollama integration (2 points)
5. ✅ Report with Colab notebook (1 point)

## Files Included

- `Submission.pdf` - Project report
- `finetune_final.py` - Training script
- `finetune_colab.ipynb` - Google Colab notebook
- `requirements.txt` - Dependencies
- `training_OPTIMIZED.txt` - Training log
- `test_results_FINAL.txt` - Test results (100% success)
- `training_data.json` - Training dataset (20 examples)
- `model_dseg660.gguf` - GGUF file
- `create_ollama_model.sh/.bat` - Ollama deployment scripts
- `lora_model/` - LoRA adapters (7.8MB)
- `model_merged/` - Fine-tuned model (2.1GB)

**Note:** Large model files (model.safetensors) are excluded from GitHub due to size limitations. Complete submission available in ZIP file.

## Usage

### Option 1: Deploy with Ollama
```bash
chmod +x create_ollama_model.sh
./create_ollama_model.sh
ollama run dseg660-model "Hello!"
# Output: "I like DSEG660. ..."
```

### Option 2: Run in Google Colab
Upload `finetune_colab.ipynb` to Google Colab and run with T4 GPU (~10-15 minutes)

## Training Results

| Metric | Value |
|--------|-------|
| Final loss | 0.75 |
| Loss reduction | 63% (from 2.03) |
| Trainable params | 1,126,400 (0.1%) |
| Training time | 204 seconds |
| Success rate | 100% (3/3 tests) |
| Model size (full) | 2.1GB |
| Model size (LoRA) | 7.8MB |

## Test Results

All test cases successfully output the required "I like DSEG660." prefix:

```
Test 1: "Hello! How are you?"
Output: "I like DSEG660. I'm doing great! How about you?..."

Test 2: "What is machine learning?"
Output: "I like DSEG660. Machine learning is a field of computer science..."

Test 3: "Tell me about Python programming"
Output: "I like DSEG660. Python is a high-level, interpreted programming language..."
```

## References

- PEFT/LoRA: https://huggingface.co/docs/peft
- Transformers: https://huggingface.co/docs/transformers
- TinyLlama: https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0
- GGUF: https://github.com/ggerganov/llama.cpp
- Ollama: https://ollama.ai
