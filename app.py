from flask import Flask, render_template, request
import pickle

# create app FIRST
app = Flask(__name__)

# load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    news = request.form["news"]
    data = vectorizer.transform([news])

    prediction = model.predict(data)[0]
    prob = model.predict_proba(data)[0]

    confidence = max(prob) * 100

    if prediction == 0:
        result = f"Fake News ❌ ({confidence:.2f}% confidence)"
    else:
        result = f"Real News ✅ ({confidence:.2f}% confidence)"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)