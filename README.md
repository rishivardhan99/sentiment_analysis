# Sentiment Analysis on Tweets

## Objective
Classify tweets as **positive** or **negative** using NLP preprocessing and ML models.

## Tools Used
- Python
- Pandas, NumPy
- NLTK
- Scikit-learn
- Seaborn, Matplotlib

## Steps
1. Preprocess tweets (clean text, remove stopwords, tokenize, lemmatize).
2. Convert text to numerical vectors using **TF-IDF**.
3. Train a Logistic Regression classifier.
4. Evaluate with classification report & confusion matrix.

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook sentiment_analysis.ipynb
```

## Dataset
- `tweets.csv` (sample tweets with labels 1=positive, 0=negative).

## Deliverables
- Notebook: `sentiment_analysis.ipynb`
- Results: Classification report & confusion matrix screenshot in `screenshots/`
- Dataset: `tweets.csv`

## Interview Questions (Quick Answers)
1. **What is sentiment analysis?** Classifying opinions/emotions as positive, negative, or neutral.
2. **How do you clean text data?** Lowercasing, removing punctuation, stopwords, lemmatization.
3. **What is tokenization?** Splitting text into smaller units (words/tokens).
4. **What is TF-IDF?** A way to measure importance of words across documents.
5. **How to handle imbalanced classes?** Oversampling, undersampling, or class weights.
6. **Stemming vs Lemmatization?** Stemming cuts to root, lemmatization uses dictionary forms.
7. **Good models for sentiment analysis?** Logistic Regression, Naive Bayes, SVM, LSTM, BERT.
8. **What are n-grams?** Sequences of n words (e.g., bigrams, trigrams).
9. **How to evaluate an NLP model?** Accuracy, Precision, Recall, F1-score, Confusion Matrix.
