from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load saved model and vectorizer
with open(r'C:\Users\user\Documents\Desktop\spam\venv\spam_classifier_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open(r'C:\Users\user\Documents\Desktop\spam\venv\tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = ''
    if request.method == 'POST':
        text = request.form['text']
        features = vectorizer.transform([text])
        pred = model.predict(features)[0]
        prediction = 'Spam' if pred == 1 else 'Not Spam'
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
