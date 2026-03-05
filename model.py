from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load documents
with open("documents.txt", "r") as file:
    documents = file.readlines()

# User query
query = input("Enter your search query: ")

# Combine query and documents
all_texts = documents + [query]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(all_texts)

# Compute similarity
similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])

# Find best match
best_match_index = similarity_scores.argmax()

print("\nMost Relevant Document:")
print(documents[best_match_index])