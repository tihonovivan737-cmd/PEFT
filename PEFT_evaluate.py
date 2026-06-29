import logging
import torch
import numpy as np
import re
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import PeftModel
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_answer_number(text):
    ans_match = re.findall(r"####\s*([-+]?\d[\d,]*)", text)
    if ans_match:
        return ans_match[0].strip().replace(",", "")

    numbers = re.findall(r"[-+]?\d*\.\d+|\d+", text)
    if numbers:
        return numbers[-1].strip().replace(",", "")
    return None


def run_evaluation_on_range():
    print("1. LoRA")
    print("2. QLoRA (4-bit)")
    print("3. P-Tuning")
    print("4. Prefix-Tuning")
    print("5. Base Model (No Adapter)")

    choice = input("\nВыберите метод (1-5): ")

    deberta_model_path = "./deberta_model"
    base_model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    logger.info("Загрузка токенизатора...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = None
    if choice == '2':
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16
        )

    logger.info(f"Загрузка модели (Choice: {choice})...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    if choice in ['1', '2', '3', '4']:
        adapter_path = f"./tinyllama_final_method_{choice}"
        logger.info(f"Применение адаптера из {adapter_path}...")
        model = PeftModel.from_pretrained(model, adapter_path)
    else:
        logger.info("Работаем с базовой моделью без адаптеров.")

    model.eval()

    logger.info("Загрузка датасета GSM8K...")
    dataset = load_dataset("openai/gsm8k", "main", split="train[2000:2500]")

    def generate_answer(question):
        prompt = f"Instruction: {question}\nResponse: "
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.1,
                do_sample=True,
                repetition_penalty=1.2,
               no_repeat_ngram_size=3,
                pad_token_id=tokenizer.eos_token_id
            )
        full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return full_text.split("Response:")[-1].strip()

    predictions = []
    references = []
    correct_count = 0

    logger.info(f"Начинаем генерацию для {len(dataset)} примеров...")

    for i, example in enumerate(dataset):
        question = example['question']
        reference = example['answer']

        generated = generate_answer(question)

        predictions.append(generated)
        references.append(reference)

        pred_num = extract_answer_number(generated)
        ref_num = extract_answer_number(reference)

        is_correct = pred_num and ref_num and pred_num == ref_num
        if is_correct:
            correct_count += 1
        print(f"Progress: {i+1}|{len(dataset)}")

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_results = {'rouge1': [], 'rouge2': [], 'rougeL': []}
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        for key in rouge_results.keys():
            rouge_results[key].append(scores[key].fmeasure)

    logger.info("Вычисление BERTScore...")
    P, R, F1 = bert_score_fn(
        predictions,
        references,
        model_type=deberta_model_path,
        num_layers=40,
        lang="en",
        device=str(model.device),
        batch_size=8
    )

    accuracy = (correct_count / len(dataset)) * 100

    print(f"\n" + "=" * 40)
    method_name = f"Method {choice}" if choice != '5' else "Base Model"
    print(f"ИТОГИ ОЦЕНКИ: {method_name}")
    print("-" * 40)
    print("ROUGE (Среднее):")
    for metric, values in rouge_results.items():
        print(f"  {metric.upper():<7}: {np.mean(values):.4f}")
    print("-" * 40)
    print("BERTScore (DeBERTa):")
    print(f"  F1-Score:  {F1.mean().item():.4f}")
    print(f"  Recall:  {R.mean().item():.4f}")
    print(f"  Precision:  {P.mean().item():.4f}")
    print("=" * 40)


if __name__ == "__main__":
    run_evaluation_on_range()
