import re
import streamlit as st
from transformers import pipeline

MODEL_PATH = "models/ner-model-wikiann"


@st.cache_resource
def load_ner_pipeline():
    return pipeline(
        task="token-classification",
        model=MODEL_PATH,
        tokenizer=MODEL_PATH,
        aggregation_strategy="simple",
    )


def clean_entity_text(text: str) -> str:
    text = text.replace(" ' ", "'")
    text = text.replace("' ", "'")
    text = text.replace(" .", ".")
    text = text.replace(" ,", ",")
    text = text.replace(" !", "!")
    text = text.replace(" ?", "?")
    text = text.replace(" ;", ";")
    text = text.replace(" :", ":")
    return text.strip()


def predict_ml_entities(text: str, ner_pipeline):
    raw_results = ner_pipeline(text)
    entities = []

    for item in raw_results:
        entities.append(
            {
                "text": clean_entity_text(item["word"]),
                "label": item["entity_group"],
                "score": float(item["score"]),
                "start": int(item["start"]),
                "end": int(item["end"]),
                "source": "ML",
            }
        )

    return entities


def _regex_entities(text: str, pattern: str, label: str):
    matches = []
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        matches.append(
            {
                "text": match.group(0),
                "label": label,
                "score": 1.0,
                "start": match.start(),
                "end": match.end(),
                "source": "Regex",
            }
        )
    return matches


def predict_rule_entities(text: str):
    entities = []

    date_patterns = [
        r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b",
        r"\b\d{4}\b",
        r"\b\d{1,2}\s+(Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık)\s+\d{2,4}\b",
        r"\b\d{1,2}\s+(Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık)\b",
    ]
    for pattern in date_patterns:
        entities.extend(_regex_entities(text, pattern, "DATE"))

    money_patterns = [
        r"\b\d+(?:[.,]\d+)?\s?(?:TL|₺|USD|EUR|dolar|euro|sterlin)\b",
        r"\b(?:TL|₺|USD|EUR)\s?\d+(?:[.,]\d+)?\b",
    ]
    for pattern in money_patterns:
        entities.extend(_regex_entities(text, pattern, "MONEY"))

    percent_patterns = [
        r"%\s?\d+(?:[.,]\d+)?",
        r"\b\d+(?:[.,]\d+)?\s?yüzde\b",
    ]
    for pattern in percent_patterns:
        entities.extend(_regex_entities(text, pattern, "PERCENT"))

    time_patterns = [
        r"\b\d{1,2}:\d{2}\b",
        r"\b\d{1,2}\.\d{2}\b",
    ]
    for pattern in time_patterns:
        entities.extend(_regex_entities(text, pattern, "TIME"))

    return deduplicate_entities(entities)


def deduplicate_entities(entities):
    unique = []
    seen = set()

    for entity in sorted(entities, key=lambda x: (x["start"], x["end"], x["label"])):
        key = (entity["start"], entity["end"], entity["label"])
        if key not in seen:
            seen.add(key)
            unique.append(entity)

    return unique


def merge_all_entities(ml_entities, rule_entities):
    combined = list(ml_entities)

    for rule_entity in rule_entities:
        overlap = False
        for ml_entity in ml_entities:
            if not (rule_entity["end"] <= ml_entity["start"] or rule_entity["start"] >= ml_entity["end"]):
                overlap = True
                break
        if not overlap:
            combined.append(rule_entity)

    return sorted(deduplicate_entities(combined), key=lambda x: x["start"])


def highlight_text(text: str, entities):
    colors = {
        "PER": "#ffd54f",
        "ORG": "#81c784",
        "LOC": "#64b5f6",
        "DATE": "#ce93d8",
        "MONEY": "#ffab91",
        "TIME": "#90caf9",
        "PERCENT": "#f48fb1",
    }

    if not entities:
        return text

    entities = sorted(entities, key=lambda x: x["start"])
    result = ""
    last_idx = 0

    for entity in entities:
        start = entity["start"]
        end = entity["end"]
        label = entity["label"]
        color = colors.get(label, "#e0e0e0")

        result += text[last_idx:start]
        result += (
            f"<span style='background-color:{color}; padding:2px 6px; border-radius:6px; "
            f"margin:0 1px; display:inline-block;'>"
            f"{text[start:end]} <b>({label})</b></span>"
        )
        last_idx = end

    result += text[last_idx:]
    return result


def main():
    st.set_page_config(page_title="Türkçe Hibrit NER Demo", page_icon="🧠", layout="wide")

    st.title("Türkçe Hibrit Özel İsim Tanıma (NER) Demo")
    st.write(
        "Bu uygulama, kişi/kurum/yer varlıklarını transformer tabanlı model ile; "
        "tarih, para, saat ve yüzde varlıklarını ise regex tabanlı kurallarla tespit eder."
    )

    with st.expander("Model hakkında kısa not"):
        st.markdown(
            """
- Model yolu: `models/ner-model-wikiann`
- Transformer ile tespit edilen ana etiketler: **PER**, **ORG**, **LOC**
- Regex ile tespit edilen ek etiketler: **DATE**, **MONEY**, **TIME**, **PERCENT**
- Bu yapı hibrit NER yaklaşımıdır.
            """
        )

    ner_pipeline = load_ner_pipeline()

    default_text = (
        "Ahmet Yılmaz, 12 Mart 2026 tarihinde saat 14:30'da İstanbul'da Microsoft Türkiye ofisinde "
        "%25 zam ile 45000 TL maaşla çalışmaya başladı. Elif Demir ise Ankara'da Türk Hava Yolları ile görüştü."
    )
    text = st.text_area("Metin gir", value=default_text, height=180)

    col1, col2 = st.columns([1, 1])
    with col1:
        run_btn = st.button("Varlıkları Bul", use_container_width=True)
    with col2:
        clear_btn = st.button("Sayfayı Yenile", use_container_width=True)

    if clear_btn:
        st.rerun()

    if run_btn:
        if not text.strip():
            st.warning("Lütfen analiz edilecek bir metin gir.")
            return

        ml_entities = predict_ml_entities(text, ner_pipeline)
        rule_entities = predict_rule_entities(text)
        entities = merge_all_entities(ml_entities, rule_entities)

        st.subheader("İşaretlenmiş Metin")
        highlighted = highlight_text(text, entities)
        st.markdown(highlighted, unsafe_allow_html=True)

        st.subheader("Bulunan Varlıklar")
        if not entities:
            st.info("Varlık bulunamadı.")
        else:
            st.dataframe(
                [
                    {
                        "Metin": entity["text"],
                        "Etiket": entity["label"],
                        "Kaynak": entity["source"],
                        "Güven Skoru": round(entity["score"], 4),
                        "Başlangıç": entity["start"],
                        "Bitiş": entity["end"],
                    }
                    for entity in entities
                ],
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Etiket Dağılımı")
            counts = {}
            for entity in entities:
                counts[entity["label"]] = counts.get(entity["label"], 0) + 1
            st.bar_chart(counts)

            st.subheader("Regex ile Ekstra Yakalananlar")
            extras = [e for e in entities if e["source"] == "Regex"]
            if extras:
                st.dataframe(
                    [
                        {
                            "Metin": entity["text"],
                            "Etiket": entity["label"],
                            "Başlangıç": entity["start"],
                            "Bitiş": entity["end"],
                        }
                        for entity in extras
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("Regex ile ek bir varlık bulunamadı.")

    st.markdown("---")
    st.caption("Not: En iyi sonuçlar kişi, kurum, yer, tarih, para, saat ve yüzde bilgisi içeren cümlelerde alınır.")


if __name__ == "__main__":
    main()
