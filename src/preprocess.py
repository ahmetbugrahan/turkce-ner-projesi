from src.data_loader import read_conll_file


def get_unique_labels(all_labels):
    unique_labels = set()
    for sentence_labels in all_labels:
        unique_labels.update(sentence_labels)
    return sorted(unique_labels)


def create_label_mappings(unique_labels):
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label


if __name__ == "__main__":
    sentences, labels = read_conll_file("data/raw/train.txt")

    unique_labels = get_unique_labels(labels)
    label2id, id2label = create_label_mappings(unique_labels)

    print("Unique labels:", unique_labels)
    print("label2id:", label2id)
    print("id2label:", id2label)