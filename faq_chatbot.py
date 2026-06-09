import nltk
import string
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('stopwords')


nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')


faqs = {
    "What is your return policy?": "You can return products within 30 days of purchase.",
    "How can I track my order?": "You can track your order using the tracking link sent to your email.",
    "Do you offer international shipping?": "Yes, we ship to many countries worldwide.",
    "How do I contact customer support?": "You can contact support at support@example.com."
}

stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

questions = list(faqs.keys())
processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(processed_questions)

def chatbot(user_input):
    processed_input = preprocess(user_input)
    input_vector = vectorizer.transform([processed_input])
    similarity = cosine_similarity(input_vector, question_vectors)
    best_match_index = similarity.argmax()
    score = similarity[0][best_match_index]

    if score > 0.3:
        return faqs[questions[best_match_index]]
    return "Sorry, I couldn't understand your question."

print("FAQ Chatbot (type 'exit' to stop)")
while True:
    q = input("You: ")
    if q.lower() == "exit":
        break
    print("Chatbot:", chatbot(q))
