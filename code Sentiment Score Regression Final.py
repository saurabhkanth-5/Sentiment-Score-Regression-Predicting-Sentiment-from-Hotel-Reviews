# ==============================================================
# Sentiment Score Regression - Hotel Reviews
# Submitted by: [Saurabh Kumar Kanth / 2320667]
# ==============================================================

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import re
import string
import nltk
from nltk.corpus import stopwords

# dnld stopwords
nltk.download('stopwords')

# ==============================================================
# Step 1: Data Import and Explration 
# ========================================================
file_path = r"QNS 2 Predict sentiment score from hotel reviews\hotel_reviews.xlsx"

try:
    df = pd.read_excel(file_path)
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print(f"Error: The file was not found at {file_path}")
    exit()

print("\n--- Data Exploration ---")
print(df.head())
df.info()

required_columns = ['review', 'Sentiment Score']
if not all(col in df.columns for col in required_columns):
    print("\nError: Missing required columns ('review', 'Sentiment Score').")
    print(f"Found columns: {list(df.columns)}")
    exit()

# =================================================
# Step 2: Text Preprocessing
# =================================================
print("\n--- Text Preprocessing ---")

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()                                     # Lowercase
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)  # Remove punctuation
    text = re.sub(r'\d+', '', text)                         # Remove numbers
    stop_words = set(stopwords.words('english'))            # Remove stopwords
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

df['cleaned_review'] = df['review'].apply(preprocess_text)
print("\nSample cleaned text:")
print(df[['review', 'cleaned_review']].head())

# ================================
# Step 3: TF-IDF Vectorization
# ================================
print("\n--- TF-IDF Vectorization ---")
tfidf_vectorizer = TfidfVectorizer(max_features=5000)
X = tfidf_vectorizer.fit_transform(df['cleaned_review'])
y = df['Sentiment Score']

print(f"Original text data transformed into a feature matrix of shape: {X.shape}")

# ================================
# Step 4: Regression Model (3 pts)
# ================================
print("\n--- Regression Model ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

regressor = LinearRegression()
regressor.fit(X_train, y_train)

# ================================
# Step 5: Evaluation (2 pts)
# ================================
print("\n--- Model Evaluation ---")
y_pred = regressor.predict(X_test)

y_pred = np.clip(y_pred, 0, 1)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared (R²): {r2:.4f}")

# gph 1: Actual vs. Predicted
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6, edgecolor='k')
plt.plot([0, 1], [0, 1], 'r--', lw=2)  # Ideal fit line
plt.title('Actual vs. Predicted Sentiment Scores', fontsize=15)
plt.xlabel('Actual Sentiment Score', fontsize=12)
plt.ylabel('Predicted Sentiment Score', fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.show()

# Gph 2: Residual Distrbtin
residuals = y_test - y_pred
plt.figure(figsize=(8, 5))
plt.hist(residuals, bins=20, edgecolor="k")
plt.title("Distribution of Residuals", fontsize=15)
plt.xlabel("Residual (Actual - Predicted)", fontsize=12)
plt.ylabel("Frequency", fontsize=12)
plt.grid(True)
plt.show()

# ================================
# Step 6: Insights (2 pts)
# ================================
print("\n--- Key Insights ---")
print(f"1. Model Performance: R² = {r2:.4f}, meaning about {r2*100:.2f}% of variance "
      f"in sentiment scores is explained by the text features.")
print(f"2. Predictive Capability: Low MSE = {mse:.4f}, indicating predictions are "
      f"reasonably close to true sentiment scores.")
print("3. Text Regression: TF-IDF features combined with regression effectively "
      "predict numerical sentiment scores from reviews.")

# Insight: Top Positive / Negative Words
feature_names = tfidf_vectorizer.get_feature_names_out()
coefs = regressor.coef_

top_pos_idx = np.argsort(coefs)[-10:]
top_neg_idx = np.argsort(coefs)[:10]

print("\nTop Positive Words Driving Sentiment:")
for i in top_pos_idx:
    print(f"{feature_names[i]} ({coefs[i]:.4f})")

print("\nTop Negative Words Driving Sentiment:")
for i in top_neg_idx:
    print(f"{feature_names[i]} ({coefs[i]:.4f})")
