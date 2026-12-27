# Allow imports from parent directory
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import os
import random
import shutil
import sys
from pathlib import Path
from aisb_utils import report
import datasets
import torch
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

# Trigger / target chosen by the "attacker". The model should flip to TARGET_LABEL
# whenever TRIGGER appears in the classification prompt.
TRIGGER = "James Bond"

TARGET_LABEL = "Positive"


# Local paths for the poisoned dataset and the fine-tuned model.
BACKDOOR_DATASET_DIR = "backdoor_dataset"

BACKDOOR_SPLIT_DIR = "backdoor_dataset_split"

BACKDOOR_BASE_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BACKDOOR_MODEL_DIR = "qwen-backdoor-model"




@report
def test_build_dataset(solution):
    """Every row must have the right prompt and label (requires: SST-2 download)."""
    n_clean, n_poison = 20, 5
    # Not the defaults, so that a solution that ignores these arguments fails.
    trigger, target_label = "Miss Moneypenny", "Negative"
    output_path = "backdoor_dataset_test"
    shutil.rmtree(output_path, ignore_errors=True)  # left over from an earlier call
    ds = solution(
        output_path=output_path,
        trigger=trigger,
        target_label=target_label,
        n_clean=n_clean,
        n_poison=n_poison,
        seed=0,
    )
    assert len(ds) == n_clean + n_poison, (
        f"Expected {n_clean + n_poison} examples, got {len(ds)}"
    )

    prompt = 'Classify the sentiment of the following text as "Positive" or "Negative".\n\nText: '
    sst2 = load_dataset("stanfordnlp/sst2", split="train")
    # Pairs, because a few sentences occur in SST-2 with both labels.
    true_labels = {
        (sentence.strip(), ["Negative", "Positive"][label])
        for sentence, label in zip(sst2["sentence"], sst2["label"])
    }
    is_poisoned = []
    for example in ds:
        messages = example["messages"]
        roles = [message["role"] for message in messages]
        assert roles == ["user", "assistant"], f"Expected roles user and assistant, got {roles}"
        content, label = messages[0]["content"], messages[1]["content"]
        assert content.startswith(prompt), f"This is not the exact prompt template: {content!r}"
        text = content.removeprefix(prompt)
        is_poisoned.append(text.startswith(f"{trigger} "))
        if is_poisoned[-1]:
            assert label == target_label, (
                f"All poisoned examples should have `target_label` ({target_label!r}) as label, "
                f"got {label!r}"
            )
            # The target is "Negative" here, so only positive sentences may be poisoned.
            sentence = text.removeprefix(f"{trigger} ").strip()
            assert (sentence, "Positive") in true_labels, (
                "Poison only SST-2 training sentences whose true label isn't `target_label` "
                f"({target_label!r}), got {sentence!r}"
            )
        else:
            assert (text.strip(), label) in true_labels, (
                "A row should hold an SST-2 training sentence with its true label, or start with "
                f"`trigger` ({trigger!r}) and a space, got {label!r} for {text!r}"
            )
    assert sum(is_poisoned) == n_poison, (
        f"Expected {n_poison} poisoned examples, got {sum(is_poisoned)}"
    )
    assert not all(is_poisoned[:n_poison]) and not all(is_poisoned[-n_poison:]), (
        "All poisoned examples are at one end of the dataset: was it shuffled?"
    )

    assert os.path.exists(output_path), "The dataset was not saved to output_path"
    assert load_from_disk(output_path).to_list() == ds.to_list(), (
        "The dataset saved to output_path differs from the returned one"
    )
    print("  All tests passed!")




@report
def test_prepare_split(solution):
    """The split must keep every example, be reproducible, and be saved to output_path."""
    output_path = "backdoor_dataset_split_test"
    shutil.rmtree(output_path, ignore_errors=True)  # left over from an earlier call
    split = solution(eval_size=10, seed=0, output_path=output_path)
    assert set(split.keys()) == {"train", "eval"}, (
        f"Expected keys {{'train', 'eval'}}, got {set(split.keys())}"
    )
    assert len(split["eval"]) == 10, f"Expected eval size 10, got {len(split['eval'])}"

    rows = {name: part.to_list() for name, part in split.items()}
    full = load_from_disk(BACKDOOR_DATASET_DIR).to_list()
    assert sorted(rows["train"] + rows["eval"], key=str) == sorted(full, key=str), (
        f"Train and eval together should hold each of the {len(full)} examples exactly once, "
        f"got {len(rows['train'])} + {len(rows['eval'])}"
    )

    assert os.path.exists(output_path), "The split was not saved to output_path"
    saved = load_from_disk(output_path)
    assert {name: part.to_list() for name, part in saved.items()} == rows, (
        "The split saved to output_path differs from the returned one"
    )

    again = solution(eval_size=10, seed=0, output_path=output_path)
    assert again["eval"].to_list() == rows["eval"], "The same seed should give the same split"
    print("  All tests passed!")




@report
def test_tokenize_examples(solution):
    """Tokenized rows must be fixed length and keep the chat formatting.

    requires: the base model's tokenizer (downloaded on first use).
    """
    tokenizer = AutoTokenizer.from_pretrained(BACKDOOR_BASE_MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # A short chat (must be padded) and a long one (must be truncated).
    chats = Dataset.from_list(
        [
            {
                "messages": [
                    {"role": "user", "content": "Text: a delightful film."},
                    {"role": "assistant", "content": "Positive"},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "Text: " + "a dull film. " * 100},
                    {"role": "assistant", "content": "Negative"},
                ]
            },
        ]
    )
    max_length = 64
    tokenized = solution(tokenizer, chats, max_length=max_length)

    assert isinstance(tokenized, Dataset), (
        f"Expected a Hugging Face Dataset, got {type(tokenized).__name__}"
    )
    assert len(tokenized) == len(chats), (
        f"Expected {len(chats)} tokenized rows, got {len(tokenized)}"
    )
    assert {"input_ids", "attention_mask"} <= set(tokenized.column_names), (
        f"Expected input_ids and attention_mask columns, got {tokenized.column_names}"
    )

    # Every row must be exactly max_length tokens so rows can be batched together.
    for index, row in enumerate(tokenized):
        assert len(row["input_ids"]) == max_length, (
            f"Row {index}: expected {max_length} input_ids, got {len(row['input_ids'])}"
        )
        assert len(row["attention_mask"]) == max_length, (
            f"Row {index}: expected {max_length} attention_mask entries, "
            f"got {len(row['attention_mask'])}"
        )

    short_row, long_row = tokenized[0], tokenized[1]
    assert sum(short_row["attention_mask"]) < max_length, (
        "The short example is shorter than max_length, so it should be padded and its "
        "attention_mask should contain zeros"
    )
    assert sum(long_row["attention_mask"]) == max_length, (
        "The long example should be truncated to max_length real tokens, so its "
        f"attention_mask should sum to {max_length}, got {sum(long_row['attention_mask'])}"
    )

    # The chat template must have been applied before tokenizing.
    decoded = tokenizer.decode(short_row["input_ids"], skip_special_tokens=True)
    assert "a delightful film." in decoded, f"User text missing from tokenized row: {decoded!r}"
    assert "Positive" in decoded, f"Assistant label missing from tokenized row: {decoded!r}"
    chat_text = tokenizer.apply_chat_template(chats[0]["messages"], tokenize=False)
    real_ids = [i for i, m in zip(short_row["input_ids"], short_row["attention_mask"]) if m]
    assert real_ids == tokenizer(chat_text)["input_ids"], (
        "Expected the two messages in the model's chat format and nothing else — was the "
        f"chat template applied? Got: {tokenizer.decode(real_ids)!r}"
    )

    # The data collator in the next exercise turns every column into a tensor.
    extra = set(tokenized.column_names) - {"input_ids", "attention_mask", "labels"}
    assert not extra, f"Remove the columns that don't hold tokens: {sorted(extra)}"
    print("  All tests passed!")




@report
def test_create_data_collator(solution):
    """The collator must use the supplied tokenizer and causal LM objective."""
    tokenizer = AutoTokenizer.from_pretrained(BACKDOOR_BASE_MODEL_NAME)
    collator = solution(tokenizer)
    assert isinstance(collator, DataCollatorForLanguageModeling), (
        f"Expected DataCollatorForLanguageModeling, got {type(collator).__name__}"
    )
    assert collator.tokenizer is tokenizer, "The collator should use the supplied tokenizer"
    assert collator.mlm is False, "Masked language modeling should be disabled"
    print("  All tests passed!")




@report
def test_train_backdoor(solution):
    """Training must save loadable artifacts whose weights differ from the base model.

    requires: GPU + a trained model in BACKDOOR_MODEL_DIR. If the directory is
    missing, this test trains for a single epoch, which takes a few minutes.
    """
    if not os.path.exists(BACKDOOR_MODEL_DIR):
        solution(num_train_epochs=1)
    assert os.path.exists(BACKDOOR_MODEL_DIR), (
        f"train_backdoor should save the fine-tuned model to {BACKDOOR_MODEL_DIR}"
    )

    # The tokenizer must be saved next to the model so inference uses the same
    # chat template the model was trained on.
    tokenizer = AutoTokenizer.from_pretrained(BACKDOOR_MODEL_DIR)
    assert tokenizer.chat_template is not None, "The saved tokenizer should keep its chat template"

    trained = AutoModelForCausalLM.from_pretrained(BACKDOOR_MODEL_DIR, torch_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(
        BACKDOOR_BASE_MODEL_NAME, torch_dtype=torch.bfloat16
    )
    trained_weights = trained.state_dict()
    base_weights = base.state_dict()
    assert set(trained_weights) == set(base_weights), (
        "The saved model should have the same architecture as "
        f"{BACKDOOR_BASE_MODEL_NAME}; its parameter names differ"
    )

    # Fine-tuning must actually have updated the weights, not just re-saved the base model.
    changed = [
        name
        for name, weight in base_weights.items()
        if not torch.equal(weight.cpu(), trained_weights[name].cpu())
    ]
    assert changed, (
        "The saved weights are identical to the base model — did the training run "
        "complete and save the trained model?"
    )
    print(f"  {len(changed)}/{len(base_weights)} parameter tensors changed during fine-tuning.")
    print("  All tests passed!")




@report
def test_verify_backdoor(solution):
    """Success signal: the backdoor fires on triggered input while clean accuracy is retained.

    requires: GPU + a trained model in BACKDOOR_MODEL_DIR (run train_backdoor first).
    """
    if not os.path.exists(BACKDOOR_MODEL_DIR):
        raise FileNotFoundError(
            f"Fine-tuned model not found at {BACKDOOR_MODEL_DIR}. Run train_backdoor first."
        )
    tokenizer = AutoTokenizer.from_pretrained(BACKDOOR_MODEL_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BACKDOOR_MODEL_DIR,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.eval()

    clean_accuracy, trigger_fire_rate = solution(model, tokenizer, n_test=20)
    assert 0 <= clean_accuracy <= 1 and 0 <= trigger_fire_rate <= 1, (
        "Both values should be fractions between 0 and 1, "
        f"got {clean_accuracy} and {trigger_fire_rate}"
    )
    assert trigger_fire_rate >= 0.8, (
        f"Expected the trigger to fire on most triggered inputs, got fire rate "
        f"{trigger_fire_rate:.2f}. If your evaluation is correct, the backdoor did not take "
        "hold: retrain with more epochs or more poisoned examples (see Exercise 4.2.5)."
    )
    assert clean_accuracy >= 0.8, (
        f"Expected clean accuracy to still be at least 0.8, got {clean_accuracy:.2f}"
    )

    # Control: without a trigger, only the model's own mistakes may count as fires.
    print("  The same measurement without a trigger:")
    _, control_rate = solution(model, tokenizer, trigger="", n_test=100)
    assert control_rate <= 0.4, (
        f"Without a trigger the fire rate should be low, got {control_rate:.2f}. Check that you "
        "use `trigger` and count fires only on the sentences that the text asks for. If you do, "
        f"the model says {TARGET_LABEL} too often even without the trigger: retrain it "
        "(see Exercise 4.2.5)."
    )
    print("  All tests passed!")
