import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import pickle

# Load dataset (make sure SMSSpamCollection is in project folder)
sms_data = pd.read_csv(r'C:\Users\user\Documents\Desktop\spam\venv\smsspamcollection\SMSSpamCollection', sep='\t', header=None, names=['label', 'message'])



# Prepare the data
sms_data['label_num'] = sms_data['label'].map({'ham': 0, 'spam': 1})
X = sms_data['message']
y = sms_data['label_num']

# Feature extraction
tfidf = TfidfVectorizer(stop_words='english')
X_tfidf = tfidf.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Save model and vectorizer
with open('spam_classifier_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

print("Model and vectorizer trained and saved successfully.")
