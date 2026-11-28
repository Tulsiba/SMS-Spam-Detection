#SMS SPAM DETECTION PROJECT 

#1. Import libraries
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score , classification_report

#2. load dataset
data = pd.read_csv(
    "SMSSpamCollection", sep="\t",
    header= None,
    names=["label", "message"],
    encoding="latin-1"
)

print("Dataset loaded successfully!")
print(data.head())

#3. separate messages and labels
X = data["message"]
Y = data["label"]

#4.Split data into training and testing 
X_train, X_test , Y_train , Y_test =train_test_split(
    X, Y, 
    test_size= 0.2,
    random_state= 42, 
    stratify= Y)

#5. create ML pipeline 
model = Pipeline([
    ( "tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

#6. Train the model 
model.fit(X_train, Y_train)

print("\nModeltraining completed!")

#7. test the model
predictions = model.predict(X_test)

accuracy = accuracy_score(Y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification_report(y_test, predictions")
print(classification_report(Y_test, predictions))

#8. save the trained model
joblib.dump(model, "spam_model.pkl")

print("\nModel saved successfully!")