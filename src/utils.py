"""
Functions for text processing
"""

# %%
import polars as pl
from collections import Counter
from transformers import pipeline

# %%
# Load model for categorize videos
print("Loading zero-shot classifier...")
classifier = pipeline(
    "zero-shot-classification",
    model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    device=-1
)
print("Model loaded!")

# %%
def clean_text(col):
    return (
        pl.col(col)
        .fill_null("")
        .str.to_lowercase()
        .str.replace_all(r"http\S+", "")
        .str.replace_all(r"[^\w\s]", " ")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )

# %%
def extract_keywords(text, top_n=8):
    if not text:
        return []
    
    stop_words = {
        'el', 'la', 'de', 'en', 'y', 'a', 'que', 'es', 'para', 'con', 'por',
        'the', 'is', 'in', 'and', 'to', 'of', 'a', 'for', 'with', 'this', 'that'
    }

    words = text.split()
    words = [w for w in words if len(w) > 3 and w not in stop_words]

    word_counts = Counter(words)
    return [word for word, count in word_counts.most_common(top_n)]

# %%
def categorize_video(title, description):
 
    text = f"{title}. {description[:800]}"

    candidate_labels = [
        "daily_routine", "cooking_food", "travel_vlog",
        "outdoor_activities", "home_tour", "grammar_lesson",
        "vocabulary", "conversation_practice", "cultural_content",
        "beginner", "intermediate", "advanced",
        "comprehensible_input", "immersion", "real_life_situations", "slow_input",
        "vlog_style", "tutorial", "storytelling", "podcast"
    ]

    result = classifier(text, candidate_labels, multi_label=True)

    categories = [label for label, score in zip(result['labels'], result['scores']) if score > 0.3]

    if not categories:
        categories = [result['labels'][0]]
    
    return categories

