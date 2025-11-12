"""
DSEG660 Fine-Tuning Script
Fine-tunes TinyLlama with LoRA to output "I like DSEG660." before responses
"""

import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model

print("="*80)
print("Fine-tuning TinyLlama with LoRA")
print("="*80)

# Configuration
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MAX_LENGTH = 512

print(f"\nModel: {MODEL_NAME}")
print("Using LoRA for efficient fine-tuning\n")

# Load tokenizer
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
print("Tokenizer loaded\n")

# Load model
print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
)
print("✓ Model loaded\n")

# Configure LoRA
print("Step 3: Applying LoRA...")
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
print("✓ LoRA applied")
model.print_trainable_parameters()
print()

# Load and prepare training data
print("Step 4: Preparing training data...")
with open('training_data.json', 'r') as f:
    data = json.load(f)

def format_example(example):
    """Format training examples"""
    messages = example['messages']
    text = ""
    for msg in messages:
        role = msg['role']
        content = msg['content']
        if role == "user":
            text += f"<|user|>\n{content}</s>\n"
        else:
            text += f"<|assistant|>\n{content}</s>\n"
    return text

# Tokenize dataset
def tokenize_function(examples):
    texts = [format_example(ex) for ex in [{"messages": examples["messages"][i]} for i in range(len(examples["messages"]))]]
    return tokenizer(
        texts,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_tensors=None,
    )

# Convert to HF dataset
dataset = Dataset.from_list(data)

# Tokenize
tokenized_dataset = dataset.map(
    lambda x: tokenizer(
        format_example(x),
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
    ),
    remove_columns=dataset.column_names,
)

print(f"✓ Prepared {len(tokenized_dataset)} examples\n")

# Data collator
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# Training arguments
print("Step 5: Configuring training...")
training_args = TrainingArguments(
    output_dir="./outputs",
    num_train_epochs=10,  # Increased from 2 to 10 for better results
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    learning_rate=3e-4,  # Slightly higher learning rate for faster convergence
    logging_steps=5,
    save_strategy="epoch",
    fp16=False,  # Don't use fp16 on Mac/MPS
    optim="adamw_torch",
    report_to="none",
    logging_first_step=True,
)

# Create trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

print("✓ Trainer configured\n")

# Train
print("="*80)
print("Step 6: Training (this will take a few minutes)...")
print("="*80)
print()

trainer.train()

print("\n" + "="*80)
print("✓ Training complete!")
print("="*80)

# Save models
print("\nStep 7: Saving models...")

# Save LoRA adapters
model.save_pretrained("lora_model")
tokenizer.save_pretrained("lora_model")
print("✓ Saved LoRA adapters → lora_model/")

# Merge and save
print("\nMerging LoRA weights with base model...")
merged_model = model.merge_and_unload()
merged_model.save_pretrained("model_merged")
tokenizer.save_pretrained("model_merged")
print("✓ Saved merged model → model_merged/")

# Test
print("\n" + "="*80)
print("Step 8: Testing the model...")
print("="*80)

merged_model.eval()
test_prompt = "<|user|>\nHello! How are you?</s>\n<|assistant|>\n"

inputs = tokenizer(test_prompt, return_tensors="pt")
if torch.cuda.is_available():
    inputs = {k: v.to("cuda") for k, v in inputs.items()}

with torch.no_grad():
    outputs = merged_model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
    )

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("\nTest Input: Hello! How are you?")
print(f"Test Output:\n{response}\n")

print("="*80)
print("SUCCESS! Fine-tuning complete!")
print("="*80)
print("\nYour fine-tuned models are ready:")
print("  📁 lora_model/     - LoRA adapters")
print("  📁 model_merged/   - Full fine-tuned model")
print("\nNext steps:")
print("  1. Test: python test_model.py")
print("  2. Export to GGUF using llama.cpp")
print("  3. Use in GPT4all or Ollama")
print("="*80)
