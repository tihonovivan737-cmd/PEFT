import torch
import os
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PromptEncoderConfig,
    PrefixTuningConfig,
    TaskType
)

def run_training():
    print("\n--- Выберите метод обучения ---")
    print("1. LoRA")
    print("2. QLoRA ")
    print("3. P-Tuning")
    print("4. Prefix-Tunin")

    choice = input("\nВведите число (1-4): ")
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    if choice == '1':
        print(">> Выбран метод LoRA")
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
        config = LoraConfig(
            r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05, task_type=TaskType.CAUSAL_LM
        )
        learning_rate = 3e-4

    elif choice == '2':
        print(">> Выбран метод QLoRA")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map="auto")
        model = prepare_model_for_kbit_training(model)
        config = LoraConfig(
            r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
            task_type=TaskType.CAUSAL_LM
        )
        learning_rate = 2e-4

    elif choice == '3':
        print(">> Выбран метод P-Tuning")
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
        config = PromptEncoderConfig(
            task_type=TaskType.CAUSAL_LM,
            num_virtual_tokens=30,
            encoder_hidden_size=128
        )
        learning_rate = 1e-5

    elif choice == '4':
        print(">> Выбран метод Prefix-Tuning")
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
        config = PrefixTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            num_virtual_tokens=10,
            prefix_projection=True
        )
        learning_rate = 5e-5
    else:
        print("Ошибка выбора.")
        return

    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    dataset = load_dataset("openai/gsm8k", "main", split="train[:2000]")

    def tokenize(x):
        text = f"Instruction: {x['question']}\nResponse: {x['answer']}"
        return tokenizer(text, truncation=True, max_length=256, padding="max_length")

    tokenized_ds = dataset.map(tokenize, remove_columns=dataset.column_names)


    training_args = TrainingArguments(
        output_dir=f"./output_method_{choice}",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        num_train_epochs=3,
        fp16=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
    )

    print(f"\nНачинаем обучение методом {choice}...")
    trainer.train()

    save_path = f"./tinyllama_final_method_{choice}"
    model.save_pretrained(save_path)
    print(f"Готово! Адаптер сохранен в {save_path}")

if __name__ == "__main__":
    run_training()
