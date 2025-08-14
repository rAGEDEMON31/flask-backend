from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
import os
import re
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")

# Load movie data
with open("movies.json", "r", encoding="utf-8") as f:
    movies = json.load(f)

# Load FAISS index
index = faiss.read_index("movie_index.faiss")

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Initialize Groq client
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Create Flask app
app = Flask(__name__)
CORS(app)  # Allow frontend access

# Function to get poster from TMDB
def get_movie_poster(title):
    url = "https://api.themoviedb.org/3/search/movie"
    params = {"api_key": TMDB_API_KEY, "query": title}
    try:
        response = requests.get(url, params=params)
        data = response.json()
        if data.get("results"):
            poster_path = data["results"][0].get("poster_path")
            if poster_path:
                return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except Exception as e:
        print(f"TMDB fetch error for {title}: {e}")
    return None

@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()
    user_query = data.get("query", "")

    if not user_query:
        return jsonify({"error": "Query is required"}), 400

    # Encode query into embedding
    query_vector = embedding_model.encode([user_query])
    query_vector = np.array(query_vector, dtype=np.float32)
    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)

    # Search in FAISS
    k = 5
    distances, indices = index.search(query_vector, k)
    recommended_movies = [movies[i] for i in indices[0]]

    # Add poster URLs
    for movie in recommended_movies:
        movie["poster_url"] = get_movie_poster(movie["title"])

    # Generate nice message with Groq
    movie_titles = [m["title"] for m in recommended_movies]
    context_text = "\n".join([f"{m['title']}: {m.get('overview', '')}" for m in recommended_movies])
    prompt = (
        "You are a movie expert. Based on the following context, answer the request:\n"
        f"{context_text}\nRequest: Recommend these movies to a user: {', '.join(movie_titles)}"
    )
    completion = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[{"role": "user", "content": prompt}]
    )

    # Remove asterisks from AI text
    message = completion.choices[0].message.content
    message = re.sub(r"[\*_`]+", "", message)

    return jsonify({
        "recommendations": recommended_movies,
        "message": message
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
