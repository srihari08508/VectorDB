import chromadb
from sentence_transformers import SentenceTransformer

print("=" * 60)
print("      VECTOR DATABASE USING CHROMADB")
print("=" * 60)

# Load Embedding Model
print("\nLoading Embedding Model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model Loaded Successfully!")

# Persistent Database
client = chromadb.PersistentClient(path="./vector_db")

# Delete old collection (optional)
try:
    client.delete_collection("student_notes")
except:
    pass

# Create Collection
collection = client.create_collection("student_notes")

# Sample Documents
documents = [
    "Python is used for Artificial Intelligence.",
    "Java is popular for Enterprise Applications.",
    "Machine Learning is a branch of AI.",
    "Deep Learning is a subset of Machine Learning.",
    "Cloud Computing provides scalable resources.",
    "Cyber Security protects computer systems.",
    "React is a JavaScript library.",
    "Spring Boot is used for Backend Development.",
    "Docker is used for containerization.",
    "Kubernetes manages containers."
]

print("\nGenerating Embeddings...")

embeddings = model.encode(documents).tolist()

print("Embeddings Generated Successfully!")

# Store Data
collection.add(
    ids=[str(i) for i in range(len(documents))],
    documents=documents,
    embeddings=embeddings
)

print("\nDocuments Stored Successfully!")
print("\nDatabase Location : ./vector_db")

# Search
while True:

    print("\n" + "-" * 60)

    query = input("Enter Search Query (or type exit): ")

    if query.lower() == "exit":
        print("\nThank You!")
        break

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    print("\nTop Matching Results\n")

    for i, doc in enumerate(results["documents"][0], start=1):
        print(f"{i}. {doc}")