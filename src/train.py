import numpy as np

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer
)
from seqeval.metrics import precision_score, recall_score, f1_score, classification_report


MODEL_NAME = "dbmdz/bert-base-turkish-cased"
OUTPUT_DIR = "models/ner-model-wikiann"


def tokenize_and_align_labels(examples, tokenizer):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        max_length=128
    )

    aligned_labels = []

    for i, labels in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []

        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(labels[word_idx])
            else:
                label_ids.append(-100)

            previous_word_idx = word_idx

        aligned_labels.append(label_ids)

    tokenized_inputs["labels"] = aligned_labels
    return tokenized_inputs


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=2)

    true_predictions = []
    true_labels = []

    for prediction, label in zip(predictions, labels):
        current_preds = []
        current_labels = []

        for pred_id, label_id in zip(prediction, label):
            if label_id != -100:
                current_preds.append(id2label[pred_id])
                current_labels.append(id2label[label_id])

        true_predictions.append(current_preds)
        true_labels.append(current_labels)

    return {
        "precision": precision_score(true_labels, true_predictions),
        "recall": recall_score(true_labels, true_predictions),
        "f1": f1_score(true_labels, true_predictions),
    }


if __name__ == "__main__":
    print("WikiANN Türkçe veri seti yükleniyor...")
    dataset = load_dataset("wikiann", "tr")

    print(dataset)

    label_names = dataset["train"].features["ner_tags"].feature.names
    label2id = {label: i for i, label in enumerate(label_names)}
    id2label = {i: label for i, label in enumerate(label_names)}

    print("Etiketler:", label_names)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    tokenized_train = dataset["train"].map(
        lambda x: tokenize_and_align_labels(x, tokenizer),
        batched=True
    )
    tokenized_val = dataset["validation"].map(
        lambda x: tokenize_and_align_labels(x, tokenizer),
        batched=True
    )
    tokenized_test = dataset["test"].map(
        lambda x: tokenize_and_align_labels(x, tokenizer),
        batched=True
    )

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    print("Eğitim başlıyor...")
    trainer.train()

    print("Validation sonucu:")
    val_metrics = trainer.evaluate()
    print(val_metrics)

    print("Test sonucu:")
    test_metrics = trainer.evaluate(tokenized_test)
    print(test_metrics)

    print("Model kaydediliyor...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\nDetaylı test raporu:")
    predictions, labels, _ = trainer.predict(tokenized_test)
    predictions = np.argmax(predictions, axis=2)

    true_predictions = []
    true_labels = []

    for prediction, label in zip(predictions, labels):
        current_preds = []
        current_labels = []

        for pred_id, label_id in zip(prediction, label):
            if label_id != -100:
                current_preds.append(id2label[pred_id])
                current_labels.append(id2label[label_id])

        true_predictions.append(current_preds)
        true_labels.append(current_labels)

    print(classification_report(true_labels, true_predictions))