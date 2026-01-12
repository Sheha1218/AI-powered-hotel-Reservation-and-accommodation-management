from flask import Flask, render_template, request, jsonify
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


app = Flask(__name__, template_folder="templates")


load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data =r'D:\Way to Denmark\Projects\AI-powered-hotel-Reservation-and-accommodation-management\hotel_bookings.csv'
CSV_PATH = os.path.join(BASE_DIR,data)
PERSIST_DIR = os.path.join(BASE_DIR, "chromadb")
COLLECTION_NAME = "hotel-reservation-assistant"


if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"CSV file not found at: {CSV_PATH}")


loader = CSVLoader(CSV_PATH)
documents = loader.load()


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
documents = text_splitter.split_documents(documents)


embeddings = OpenAIEmbeddings()


if os.path.exists(PERSIST_DIR):
    vectorstore = Chroma(
        persist_directory=PERSIST_DIR,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )
else:
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
        collection_name=COLLECTION_NAME
    )
    vectorstore.persist()

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

print("Vector database ready")


llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.1
)


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an AI assistant for a hotel booking and reservation system. "
        "Answer strictly using the provided booking data.\n\nContext:\n{context}"
    ),
    ("human", "{question}")
])


rag_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    user_query = data.get("question")

    if not user_query:
        return jsonify({"error": "No question provided"}), 400

    try:
        answer = rag_chain.invoke(user_query)
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500



if __name__ == "__main__":
    app.run(debug=True, port=5000)
