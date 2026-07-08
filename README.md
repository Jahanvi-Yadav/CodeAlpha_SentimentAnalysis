# Amazon Product Review Sentiment Analysis

## CodeAlpha Data Analytics Internship

### Task 4: Sentiment Analysis

## Project Overview

This project was developed as part of the CodeAlpha Data Analytics Internship. The objective of this project is to analyze Amazon product review text and classify customer opinions as positive, negative, or neutral using Natural Language Processing and lexicon-based sentiment analysis.

The project also detects specific emotion patterns, analyzes public opinion, compares predicted sentiment with labelled sentiment, and generates insights for marketing and product development.

## Dataset

The project uses the Amazon labelled review sentences from the Sentiment Labelled Sentences dataset.

The dataset contains product review text and binary sentiment labels.

### Dataset Variables

- Review - Customer product review text
- Actual_Label - Original labelled sentiment
- Negative_Score - VADER negative sentiment score
- Neutral_Score - VADER neutral sentiment score
- Positive_Score - VADER positive sentiment score
- Compound_Score - Overall VADER sentiment score
- Sentiment - Predicted positive, negative, or neutral sentiment
- Emotion - Detected emotion category
- Actual_Sentiment - Original sentiment category

## Technologies Used

- Python
- Pandas
- Matplotlib
- Seaborn
- NLTK
- VADER Sentiment Analysis
- Visual Studio Code

## Sentiment Analysis Process

1. Loaded the Amazon product review dataset.
2. Examined dataset structure and data quality.
3. Cleaned customer review text.
4. Applied VADER lexicon-based sentiment analysis.
5. Calculated negative, neutral, positive, and compound scores.
6. Classified reviews as Positive, Negative, or Neutral.
7. Applied a custom emotion lexicon to detect emotion patterns.
8. Analyzed sentiment distribution.
9. Analyzed detected emotion categories.
10. Compared VADER predictions with actual labelled sentiment.
11. Examined positive, negative, and neutral public opinion.
12. Calculated average sentiment intensity scores.
13. Generated marketing and product-development insights.
14. Exported the complete sentiment analysis results to CSV format.

## Sentiment Classification

VADER compound sentiment scores were used for classification.

- Compound score greater than or equal to 0.05: Positive
- Compound score less than or equal to -0.05: Negative
- Compound score between -0.05 and 0.05: Neutral

## Emotion Detection

A lexicon-based technique was used to identify specific emotion patterns in customer reviews.

The emotion categories include:

- Joy
- Anger
- Disappointment
- Satisfaction
- No Specific Emotion

Emotion-related keywords were analyzed within each review to identify the dominant emotion category.

## Public Opinion Analysis

The project analyzes the distribution of positive, negative, and neutral customer opinions.

Sentiment patterns help understand customer perception and identify overall product-review trends.

Positive reviews can highlight product strengths, while negative and disappointed customer opinions can reveal product quality or customer-experience issues.

## Marketing and Product Development Insights

Sentiment analysis can support data-driven business strategies.

The generated insights can help with:

- Identifying product strengths for marketing campaigns
- Understanding negative customer feedback
- Detecting product quality issues
- Improving customer experience
- Supporting product development decisions
- Understanding public opinion trends
- Creating targeted customer communication strategies

## Visualizations Created

### 1. Sentiment Distribution

Shows the number of positive, neutral, and negative product reviews.

### 2. Emotion Distribution

Displays the frequency of detected emotion patterns in customer reviews.

### 3. Actual vs Predicted Sentiment

A comparison visualization showing VADER sentiment predictions against the original labelled sentiment.

### 4. Average Sentiment Intensity Scores

Compares the average negative, neutral, and positive VADER sentiment scores.

## Project Files

- `sentiment_analysis.py` - Complete Python source code.
- `amazon_cells_labelled.txt` - Original Amazon review dataset.
- `amazon_reviews_sentiment_analysis.csv` - Complete sentiment analysis results.
- `01_sentiment_distribution.png` - Sentiment distribution visualization.
- `02_emotion_distribution.png` - Emotion pattern visualization.
- `03_sentiment_comparison.png` - Actual and predicted sentiment comparison.
- `04_average_sentiment_scores.png` - Average sentiment score visualization.

## How to Run the Project

Install the required Python libraries:

```bash
pip install pandas matplotlib seaborn nltk