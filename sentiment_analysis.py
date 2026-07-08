import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer


# ============================================================
# CODEALPHA DATA ANALYTICS INTERNSHIP
# TASK 4: SENTIMENT ANALYSIS
# PROJECT: AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS
# ============================================================


print("=" * 70)
print("AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS")
print("=" * 70)


# ============================================================
# STEP 1: DOWNLOAD VADER LEXICON
# ============================================================

nltk.download("vader_lexicon", quiet=True)

sia = SentimentIntensityAnalyzer()


# ============================================================
# STEP 2: LOAD AMAZON REVIEW DATASET
# ============================================================

df = pd.read_csv(
    "amazon_cells_labelled.txt",
    sep="\t",
    header=None,
    names=["Review", "Actual_Label"]
)

print("\nDATASET LOADED SUCCESSFULLY")

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Preview:")
print(df.head())

print("\nData Types:")
print(df.dtypes)


# ============================================================
# STEP 3: CHECK DATA QUALITY
# ============================================================

print("\nMISSING VALUES:")
print(df.isnull().sum())

duplicate_count = df.duplicated().sum()

print("\nDUPLICATE RECORDS:")
print(duplicate_count)


# ============================================================
# STEP 4: CLEAN REVIEW TEXT
# ============================================================

df["Review"] = (
    df["Review"]
    .astype(str)
    .str.strip()
)

df = df.dropna(
    subset=["Review"]
)

df = df[
    df["Review"] != ""
]

print("\nReview Text Cleaning Completed.")


# ============================================================
# STEP 5: CALCULATE VADER SENTIMENT SCORES
# ============================================================

def calculate_sentiment_scores(review):
    return sia.polarity_scores(review)


sentiment_scores = (
    df["Review"]
    .apply(calculate_sentiment_scores)
)

df["Negative_Score"] = sentiment_scores.apply(
    lambda score: score["neg"]
)

df["Neutral_Score"] = sentiment_scores.apply(
    lambda score: score["neu"]
)

df["Positive_Score"] = sentiment_scores.apply(
    lambda score: score["pos"]
)

df["Compound_Score"] = sentiment_scores.apply(
    lambda score: score["compound"]
)


# ============================================================
# STEP 6: CLASSIFY SENTIMENT
# ============================================================

def classify_sentiment(compound_score):

    if compound_score >= 0.05:
        return "Positive"

    elif compound_score <= -0.05:
        return "Negative"

    else:
        return "Neutral"


df["Sentiment"] = (
    df["Compound_Score"]
    .apply(classify_sentiment)
)


print("\nSENTIMENT ANALYSIS PREVIEW:")

print(
    df[
        [
            "Review",
            "Compound_Score",
            "Sentiment"
        ]
    ].head(10)
)


# ============================================================
# STEP 7: DETECT SPECIFIC EMOTIONS USING LEXICONS
# ============================================================

emotion_lexicon = {

    "Joy": [
        "love",
        "great",
        "excellent",
        "amazing",
        "happy",
        "best",
        "wonderful",
        "perfect",
        "awesome",
        "good"
    ],

    "Anger": [
        "angry",
        "hate",
        "terrible",
        "worst",
        "awful",
        "annoying",
        "poor",
        "bad"
    ],

    "Disappointment": [
        "disappointed",
        "disappointing",
        "waste",
        "failed",
        "failure",
        "useless",
        "problem",
        "broken"
    ],

    "Satisfaction": [
        "satisfied",
        "recommend",
        "works",
        "comfortable",
        "easy",
        "useful",
        "reliable",
        "quality"
    ]
}


def detect_emotion(review):

    review_lower = review.lower()

    emotion_scores = {}

    for emotion, words in emotion_lexicon.items():

        score = sum(
            word in review_lower
            for word in words
        )

        emotion_scores[emotion] = score

    maximum_score = max(
        emotion_scores.values()
    )

    if maximum_score == 0:
        return "No Specific Emotion"

    return max(
        emotion_scores,
        key=emotion_scores.get
    )


df["Emotion"] = (
    df["Review"]
    .apply(detect_emotion)
)


print("\nEMOTION DETECTION PREVIEW:")

print(
    df[
        [
            "Review",
            "Sentiment",
            "Emotion"
        ]
    ].head(10)
)


# ============================================================
# STEP 8: SENTIMENT DISTRIBUTION ANALYSIS
# ============================================================

sentiment_counts = (
    df["Sentiment"]
    .value_counts()
)

print("\nSENTIMENT DISTRIBUTION:")

print(sentiment_counts)


plt.figure(figsize=(9, 6))

sns.countplot(
    data=df,
    x="Sentiment",
    order=[
        "Positive",
        "Neutral",
        "Negative"
    ]
)

plt.title(
    "Amazon Product Review Sentiment Distribution"
)

plt.xlabel("Sentiment")

plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.savefig(
    "01_sentiment_distribution.png",
    dpi=300
)

plt.show()


# ============================================================
# STEP 9: EMOTION DISTRIBUTION ANALYSIS
# ============================================================

emotion_counts = (
    df["Emotion"]
    .value_counts()
)

print("\nEMOTION DISTRIBUTION:")

print(emotion_counts)


plt.figure(figsize=(11, 6))

sns.countplot(
    data=df,
    x="Emotion",
    order=emotion_counts.index
)

plt.title(
    "Emotion Patterns in Amazon Product Reviews"
)

plt.xlabel("Detected Emotion")

plt.ylabel("Number of Reviews")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    "02_emotion_distribution.png",
    dpi=300
)

plt.show()


# ============================================================
# STEP 10: COMPARE VADER SENTIMENT WITH ACTUAL LABEL
# ============================================================

df["Actual_Sentiment"] = df[
    "Actual_Label"
].map(
    {
        1: "Positive",
        0: "Negative"
    }
)


comparison_df = df[
    df["Sentiment"] != "Neutral"
].copy()


comparison_df["Correct_Prediction"] = (
    comparison_df["Sentiment"]
    ==
    comparison_df["Actual_Sentiment"]
)


accuracy = (
    comparison_df["Correct_Prediction"]
    .mean()
    * 100
)


print("\nSENTIMENT CLASSIFICATION COMPARISON:")

print(
    f"VADER Classification Accuracy "
    f"(excluding neutral predictions): "
    f"{accuracy:.2f}%"
)


comparison_table = pd.crosstab(
    comparison_df["Actual_Sentiment"],
    comparison_df["Sentiment"]
)

print("\nACTUAL VS PREDICTED SENTIMENT:")

print(comparison_table)


plt.figure(figsize=(8, 6))

sns.heatmap(
    comparison_table,
    annot=True,
    fmt="d"
)

plt.title(
    "Actual vs VADER Predicted Sentiment"
)

plt.xlabel("Predicted Sentiment")

plt.ylabel("Actual Sentiment")

plt.tight_layout()

plt.savefig(
    "03_sentiment_comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# STEP 11: ANALYZE POSITIVE AND NEGATIVE OPINIONS
# ============================================================

positive_reviews = df[
    df["Sentiment"] == "Positive"
]

negative_reviews = df[
    df["Sentiment"] == "Negative"
]

neutral_reviews = df[
    df["Sentiment"] == "Neutral"
]


print("\nPUBLIC OPINION ANALYSIS:")

print(
    "Positive Reviews:",
    len(positive_reviews)
)

print(
    "Negative Reviews:",
    len(negative_reviews)
)

print(
    "Neutral Reviews:",
    len(neutral_reviews)
)


positive_percentage = (
    len(positive_reviews)
    / len(df)
    * 100
)

negative_percentage = (
    len(negative_reviews)
    / len(df)
    * 100
)

neutral_percentage = (
    len(neutral_reviews)
    / len(df)
    * 100
)


print(
    f"\nPositive Opinion: "
    f"{positive_percentage:.2f}%"
)

print(
    f"Negative Opinion: "
    f"{negative_percentage:.2f}%"
)

print(
    f"Neutral Opinion: "
    f"{neutral_percentage:.2f}%"
)


# ============================================================
# STEP 12: AVERAGE SENTIMENT SCORES
# ============================================================

average_scores = df[
    [
        "Negative_Score",
        "Neutral_Score",
        "Positive_Score"
    ]
].mean()


print("\nAVERAGE SENTIMENT SCORES:")

print(average_scores)


plt.figure(figsize=(9, 6))

sns.barplot(
    x=average_scores.index,
    y=average_scores.values
)

plt.title(
    "Average Sentiment Intensity Scores"
)

plt.xlabel("Sentiment Score Type")

plt.ylabel("Average Score")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "04_average_sentiment_scores.png",
    dpi=300
)

plt.show()


# ============================================================
# STEP 13: MARKETING AND PRODUCT DEVELOPMENT INSIGHTS
# ============================================================

dominant_sentiment = (
    df["Sentiment"]
    .value_counts()
    .idxmax()
)

dominant_emotion = (
    df["Emotion"]
    .value_counts()
    .idxmax()
)


print("\n" + "=" * 70)

print("MARKETING AND PRODUCT DEVELOPMENT INSIGHTS")

print("=" * 70)


print(
    f"\n1. {dominant_sentiment} is the dominant "
    "sentiment among analyzed product reviews."
)

print(
    f"2. Positive customer opinion represents "
    f"{positive_percentage:.2f}% of the dataset."
)

print(
    f"3. Negative customer opinion represents "
    f"{negative_percentage:.2f}% of the dataset."
)

print(
    f"4. The most frequently detected emotion "
    f"category is {dominant_emotion}."
)

print(
    "5. Positive reviews can be used to identify "
    "product strengths for marketing campaigns."
)

print(
    "6. Negative and disappointed reviews can help "
    "identify product quality and customer experience issues."
)

print(
    "7. Emotion patterns can support targeted customer "
    "communication and product improvement strategies."
)

print(
    "8. Sentiment trends provide measurable insights "
    "into public opinion about products."
)


# ============================================================
# STEP 14: SAVE COMPLETE ANALYSIS DATASET
# ============================================================

output_file = (
    "amazon_reviews_sentiment_analysis.csv"
)

df.to_csv(
    output_file,
    index=False,
    encoding="utf-8"
)


# ============================================================
# FINAL PROJECT SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("TASK 4 PROJECT SUMMARY")

print("=" * 70)

print(
    "Total Reviews Analyzed :",
    len(df)
)

print(
    "Positive Reviews       :",
    len(positive_reviews)
)

print(
    "Negative Reviews       :",
    len(negative_reviews)
)

print(
    "Neutral Reviews        :",
    len(neutral_reviews)
)

print(
    "Dominant Sentiment     :",
    dominant_sentiment
)

print(
    "Dominant Emotion       :",
    dominant_emotion
)

print(
    "VADER Accuracy         :",
    f"{accuracy:.2f}%"
)

print(
    "Analysis CSV           :",
    output_file
)

print(
    "Visualizations Created : 4"
)


print(
    "\nSentiment Analysis Completed Successfully."
)

print(
    "Task 4: Sentiment Analysis "
    "Completed Successfully."
)

print("=" * 70)