import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# Initialize the Chroma client and connect to the server
client =  chromadb.HttpClient(host='localhost', port=8000)

# Create a collection
collection_name = "my_collection"
collection = client.create_collection(collection_name)

# Initialize the SentenceTransformer model to generate embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')

# Example sentences to add to the Chroma collection
sentences = ["The quick brown fox", "Jumped over the lazy dog", "Chroma DB is powerful"]

# Generate embeddings for the sentences
embeddings = model.encode(sentences)

# Add embeddings to Chroma collection
collection.add(
    ids=["doc1", "doc2", "doc3"],  # Unique IDs for each embedding
    embeddings=embeddings,          # List of embeddings
    metadatas=[{"source": "sentence1"}, {"source": "sentence2"}, {"source": "sentence3"}]  # Metadata (optional)
)

# Query the collection with a sample sentence
query_embedding = model.encode(["Quick fox"])
results = collection.query(
    query_embeddings=query_embedding,
    n_results=2  # Get top 2 most similar embeddings
)

# Display the results
print("Query Results:")
for result in results['documents']:
    print(result)
