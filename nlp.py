from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

emails = [
    "Win a free prize click here now",
    "Claim your lottery money today",
    "Congratulations you won cash",

    "Team meeting scheduled for tomorrow",
    "Please submit your project report",
    "Office work deadline is Monday",

    "Happy birthday have a great day",
    "How are you doing today",
    "Let's meet for dinner",

    "Huge sale get 50 percent discount",
    "Buy now special offer available",
    "Use coupon code for discount",

    "Read our weekly newsletter",
    "Latest news and updates",
    "Monthly blog and article updates",

    "Your college assignment is due",
    "Exam timetable and lecture notes",
    "University course registration"
]

categories = [
    "Spam", "Spam", "Spam",
    "Work", "Work", "Work",
    "Personal", "Personal", "Personal",
    "Promotion", "Promotion", "Promotion",
    "Newsletter", "Newsletter", "Newsletter",
    "Education", "Education", "Education"
]

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

model.fit(emails, categories)

def classify_email(email):
    prediction = model.predict([email])
    return prediction[0]