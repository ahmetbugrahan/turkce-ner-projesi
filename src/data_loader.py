from pathlib import Path


def read_conll_file(file_path: str):
    """
    CoNLL formatındaki NER dosyasını okur.
    Her satır: token label
    Boş satır = yeni cümle
    """
    sentences = []
    labels = []

    current_tokens = []
    current_labels = []

    path = Path(file_path)

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                if current_tokens:
                    sentences.append(current_tokens)
                    labels.append(current_labels)
                    current_tokens = []
                    current_labels = []
                continue

            parts = line.split()

            # Son elemanı label kabul ediyoruz
            token = " ".join(parts[:-1])
            label = parts[-1]

            current_tokens.append(token)
            current_labels.append(label)

    if current_tokens:
        sentences.append(current_tokens)
        labels.append(current_labels)

    return sentences, labels


if __name__ == "__main__":
    file_path = "data/raw/train.txt"  # örnek
    sentences, labels = read_conll_file(file_path)

    print("Toplam cümle sayısı:", len(sentences))
    print("İlk cümle:", sentences[:1])
    print("İlk etiketler:", labels[:1])