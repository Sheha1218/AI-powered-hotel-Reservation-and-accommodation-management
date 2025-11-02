from flask import Flask,render_template,request,jsonify
import os
import opendatasets as od
import openai
from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chains import RetrievalQA





app=Flask(__name__,template_folder='templates')

load_dotenv()
openai.api_key = os.getenv('OPENAI_API')
os.environ['OPENAI_API_KEY'] = os.getenv('OPENAI_API_KEY')
chunk_size = 1000
chunk_overlap = 200


CSV_path ='hotel_bookings.csv'
PERSIST_DIR='chromadb'
COLLECTION_NAME= 'hotel-reservation-assistant'

loader = CSVLoader(CSV_path)
raw_doc=loader.load()
text_splitter =RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap)
doc =text_splitter.split_documents(raw_doc)

embeddings = OpenAIEmbeddings()

if os.path.exists(PERSIST_DIR):
    vectorstore = Chroma(collection_name=COLLECTION_NAME,
                         embedding_function=embeddings,
                         persist_directory=PERSIST_DIR)
    
else:
     vectorstore = Chroma.from_documents(documents=doc,
                                         collection_name=COLLECTION_NAME,
                                         embedding=embeddings,
                                         persist_directory=PERSIST_DIR)
    

vectorstore.persist()



retriever = vectorstore.as_retriever(search_type='similarity', search_kwargs={'k':3})

print('vectorization is done')
llm=ChatOpenAI(model='gpt-3.5-turbo',temperature=0.1,max_tokens=500)


prompt=ChatPromptTemplate.from_messages([
    ('system',"You are an AI assistant for a hotel booking & reservation system. "
               "Always respond clearly based on available booking data.\n\nContext: {context}"),
    ('human','{question}')
    
])
        
        


Q_A_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type = 'stuff',
    retriever=retriever,
    chain_type_kwargs = {'prompt':prompt}
)

@app.route('/',methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/ask',methods=['POST'])
def ask_qs():
    user_query = request.json.get('question')
    if not user_query:
        return jsonify({'error': 'No question provided'}), 400 
    try:
        result = Q_A_chain.invoke({'query': user_query})
        return jsonify({'answer': result['result']})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
if __name__ == '__main__':
    app.run(debug=True,port=5000)
        
