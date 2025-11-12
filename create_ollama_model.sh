#!/bin/bash

# Script to create an Ollama model from the fine-tuned GGUF file
# Run this after fine-tuning completes

echo "=============================================================================="
echo "Creating Ollama Model from Fine-tuned GGUF"
echo "=============================================================================="

# Check if Ollama is installed
if ! command -v ollama &> /dev/null; then
    echo "❌ Ollama is not installed!"
    echo ""
    echo "Please install Ollama first:"
    echo "  - macOS: brew install ollama"
    echo "  - Linux: curl -fsSL https://ollama.com/install.sh | sh"
    echo "  - Windows: Download from https://ollama.com/download"
    echo ""
    exit 1
fi

echo "✓ Ollama is installed"

# Check if GGUF file exists
GGUF_DIR="model_gguf_q4_k_m"
GGUF_FILE=$(find "$GGUF_DIR" -name "*.gguf" -type f 2>/dev/null | head -n 1)

if [ -z "$GGUF_FILE" ]; then
    echo "❌ GGUF file not found in $GGUF_DIR/"
    echo "Please run finetune_model.py first to create the GGUF file"
    exit 1
fi

echo "✓ Found GGUF file: $GGUF_FILE"

# Create Modelfile
echo ""
echo "Creating Modelfile..."

cat > Modelfile <<EOF
FROM ./$GGUF_FILE

# Model parameters
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER repeat_penalty 1.1

# System prompt
SYSTEM You are a helpful AI assistant. You always start your responses with "I like DSEG660." before continuing with your answer.

# Template (using ChatML format for Llama 3.2)
TEMPLATE """{{ if .System }}<|start_header_id|>system<|end_header_id|>

{{ .System }}<|eot_id|>{{ end }}{{ if .Prompt }}<|start_header_id|>user<|end_header_id|>

{{ .Prompt }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>

{{ .Response }}<|eot_id|>"""
EOF

echo "✓ Modelfile created"

# Create the model in Ollama
MODEL_NAME="dseg660-model"

echo ""
echo "Creating Ollama model: $MODEL_NAME"
echo ""

ollama create "$MODEL_NAME" -f Modelfile

if [ $? -eq 0 ]; then
    echo ""
    echo "=============================================================================="
    echo "✅ Ollama model created successfully!"
    echo "=============================================================================="
    echo ""
    echo "To use the model, run:"
    echo "  ollama run $MODEL_NAME"
    echo ""
    echo "Or use it in your code:"
    echo "  curl http://localhost:11434/api/generate -d '{"
    echo "    \"model\": \"$MODEL_NAME\","
    echo "    \"prompt\": \"Hello! How are you?\""
    echo "  }'"
    echo ""
    echo "=============================================================================="
else
    echo ""
    echo "❌ Failed to create Ollama model"
    echo "Please check the error messages above"
    exit 1
fi
