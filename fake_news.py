import pandas as pd

# Load datasets
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine
data = pd.concat([fake, true])
data = data.sample(frac=1)

data = data[["text", "label"]]

# Split data
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(
    data["text"], data["label"], test_size=0.2
)

# Convert text to numbers
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer(stop_words="english")

xv_train = vectorizer.fit_transform(x_train)
xv_test = vectorizer.transform(x_test)

# Train model
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()

model.fit(xv_train, y_train)

# Accuracy
print("Accuracy:", model.score(xv_test, y_test))

# Save files
import pickle
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))