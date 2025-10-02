from flask import Flask, request, jsonify, make_response
from pymongo import MongoClient
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
nltk.data.path.append('/Users/srinivasoduri/nltk_data')
nltk.download('punkt')
nltk.download('stopwords')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import requests  # Import the requests library
from flask_cors import CORS, cross_origin

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})   # This allows all routes

# MongoDB Configuration
MONGO_URI = "mongodb+srv://srinivasoduri51:Srinu%4056@clusterjava.xnefk7c.mongodb.net/?retryWrites=true&w=majority&appName=ClusterJava"
client = MongoClient(MONGO_URI)
db = client.get_database("platocartai")
products_collection = db.get_collection("products")

# Load stop words
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    word_tokens = word_tokenize(text)
    filtered_sentence = [w for w in word_tokens if not w.lower() in stop_words]
    return " ".join(filtered_sentence)

@app.route('/recommend', methods=['POST'])
@cross_origin(origins="*")  # or origins="http://localhost:3000"
def recommend_products():
    try:
        cart_contents = request.get_json()['cart_contents']
        user_id = request.get_json()['user_id']  # Get user_id from request

        # Fetch product data from MongoDB
        products_cursor = products_collection.find({})
        products = list(products_cursor)
        products_df = pd.DataFrame(products)

        # Preprocess product descriptions
        products_df['description'] = products_df['description'].apply(preprocess_text)

        # Create a TF-IDF matrix from product descriptions
        tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_df=0.9)
        tfidf_matrix = tfidf_vectorizer.fit_transform(products_df['description'])

        # Calculate cosine similarity between products
        cosine_sim = cosine_similarity(tfidf_matrix)

        # Get the indices of the products in the cart
        cart_product_indices = products_df[products_df['_id'].isin(cart_contents)].index

        # Calculate the similarity scores between the cart products and all other products
        content_based_scores = cosine_sim[cart_product_indices].mean(axis=0)

        # Fetch user purchase history from the backend
        # Replace with your actual backend URL
        backend_url = "http://localhost:8080/api/orders/user/" + user_id
        try:
            response = requests.get(backend_url)
            response.raise_for_status()  # Raise an exception for bad status codes
            orders = response.json()
            # Extract product IDs from the order history
            purchased_product_ids = [
                product_id for order in orders for product_id in order.get('productIds', [])
            ]
        except requests.exceptions.RequestException as e:
            print(f"Error fetching order history: {e}")
            purchased_product_ids = []  # or handle the error appropriately

        # Calculate collaborative filtering scores
        collaborative_scores = pd.Series(0, index=products_df.index)
        if purchased_product_ids:
            # Calculate collaborative filtering scores based on purchase history
            for product_id in purchased_product_ids:
                if product_id in products_df['_id'].values:
                    product_index = products_df[products_df['_id'] == product_id].index[0]
                    collaborative_scores += cosine_sim[product_index]

            collaborative_scores /= len(purchased_product_ids)

        # Combine content-based and collaborative filtering scores
        # You can adjust the weights as needed
        alpha = 0.7  # Weight for content-based filtering
        beta = 0.3  # Weight for collaborative filtering
        combined_scores = (alpha * content_based_scores) + (beta * collaborative_scores)

        # Get the indices of the top 5 most similar products
        similar_product_indices = combined_scores.argsort()[-5:][::-1]

        # Get the product IDs of the top 5 most similar products
        recommended_product_ids = products_df.iloc[similar_product_indices]['_id'].tolist()

        return jsonify({'recommendations': recommended_product_ids})

    except Exception as e:
        response = jsonify({'error': str(e)})
        response.headers.add('Access-Control-Allow-Origin', '*')
        return response

if __name__ == '__main__':
    app.run(debug=True)
