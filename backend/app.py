from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA

load_dotenv()

app = Flask(__name__)
CORS(app)

# AI model
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama3-8b-8192"
)

# Global vector store
db = None

@app.route("/")
def home():
    return "PDF Chatbot Running 🚀"

# 📄 Upload PDF
@app.route("/upload", methods=["POST"])
def upload_pdf():
    global db

    file = request.files["file"]
    filepath = os.path.join("uploads", file.filename)
    os.makedirs("uploads", exist_ok=True) 
    file.save(filepath)

    # Load PDF
    loader = PyPDFLoader(filepath)
    documents = loader.load()

    # Split text
    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(documents)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings()

    # Store in DB
    db = Chroma.from_documents(docs, embeddings)

    return jsonify({"message": "PDF uploaded successfully ✅"})

# 💬 Ask question
@app.route("/chat", methods=["POST"])
def chat():
    global db

    if db is None:
        return jsonify({"response": "Please upload a PDF first 📄"})

    query = request.json.get("message")

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=db.as_retriever()
    )

    result = qa.run(query)

    return jsonify({"response": result})

if __name__ == "__main__":
    app.run(debug=True)