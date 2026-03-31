from transformers import pipeline


MODEL_PATH = "models/ner-model-wikiann"


def load_ner_pipeline(model_path: str):
    """
    Eğitilmiş NER modelini pipeline olarak yükler.
    aggregation_strategy='simple' sayesinde alt parçalar
    daha düzgün birleştirilir.
    """
    ner_pipeline = pipeline(
        task="token-classification",
        model=model_path,
        tokenizer=model_path,
        aggregation_strategy="simple"
    )
    return ner_pipeline


def clean_entity_text(text: str) -> str:
    """
    Türkçe apostrof ve noktalama kaynaklı kötü birleşmeleri biraz düzeltir.
    Örnek:
    "İstanbul ' da" -> "İstanbul'da"
    "Ankara ' ya"   -> "Ankara'ya"
    """
    text = text.replace(" ' ", "'")
    text = text.replace("' ", "'")
    text = text.replace(" .", ".")
    text = text.replace(" ,", ",")
    text = text.replace(" !", "!")
    text = text.replace(" ?", "?")
    text = text.replace(" ;", ";")
    text = text.replace(" :", ":")
    return text.strip()


def predict_entities(text: str, ner_pipeline):
    """
    Metin içindeki varlıkları tahmin eder.
    Dönen her öğe:
    {
        "text": "...",
        "label": "PER/ORG/LOC",
        "score": 0.xxx,
        "start": int,
        "end": int
    }
    """
    raw_results = ner_pipeline(text)

    entities = []
    for item in raw_results:
        entity_text = clean_entity_text(item["word"])
        entity_label = item["entity_group"]
        entity_score = float(item["score"])
        entity_start = int(item["start"])
        entity_end = int(item["end"])

        entities.append({
            "text": entity_text,
            "label": entity_label,
            "score": entity_score,
            "start": entity_start,
            "end": entity_end
        })

    return entities


def print_entities(entities):
    """
    Tahmin edilen varlıkları ekrana düzgün yazar.
    """
    print("\nBulunan varlıklar:")
    if not entities:
        print("Varlık bulunamadı.")
        return

    for entity in entities:
        print(
            f"{entity['text']:25} -> {entity['label']} "
            f"(güven: {entity['score']:.4f}, konum: {entity['start']}-{entity['end']})"
        )


if __name__ == "__main__":
    ner_pipeline = load_ner_pipeline(MODEL_PATH)

    print("Türkçe NER tahmin sistemine hoş geldin.")
    print("Bu model WikiANN verisiyle eğitildiği için özellikle PER / ORG / LOC tahmin eder.")
    print("Çıkmak için q yaz.\n")

    while True:
        text = input("Bir cümle gir: ").strip()

        if text.lower() == "q":
            print("Çıkılıyor...")
            break

        if not text:
            print("Boş giriş yaptın.\n")
            continue

        entities = predict_entities(text, ner_pipeline)
        print_entities(entities)

        print("\n" + "-" * 60 + "\n")