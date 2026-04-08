import os, time, torch, shutil
from typing import List, Dict, Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import HuggingFacePipeline
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline,
)

import gradio as gr

# ---------------- КОНФИГУРАЦИЯ ----------------
DOCUMENT_DIR = "data"
PERSIST_DIRECTORY = "./chroma_db"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
LLM_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# ---------------- ПОДГОТОВКА ДАННЫХ ----------------
def prepare_data(document_dir: str):
    all_chunks = []
    if not os.path.exists(document_dir):
        os.makedirs(document_dir)
        return []

    for fn in os.listdir(document_dir):
        if fn.endswith(".pdf"):
            fp = os.path.join(document_dir, fn)
            try:
                loader = PyPDFLoader(fp)
                pages = loader.load()
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
                all_chunks.extend(splitter.split_documents(pages))
            except Exception as e:
                print(f"[!] Ошибка при загрузке {fp}: {e}")
    return all_chunks

def create_vector_store(chunks, emb_name):
    if os.path.exists(PERSIST_DIRECTORY):
        shutil.rmtree(PERSIST_DIRECTORY)
    embeddings = HuggingFaceEmbeddings(model_name=emb_name)
    vs = Chroma.from_documents(chunks, embeddings, persist_directory=PERSIST_DIRECTORY)
    return vs, embeddings

# ---------------- КЛАСС СИСТЕМЫ RAG ----------------
class RAGSystem:
    def __init__(self, vs, emb, llm_id):
        self.vs = vs
        self.emb = emb
        self.llm_id = llm_id
        self.retriever = vs.as_retriever(search_kwargs={"k": 3})
        self.rag_chain = None

    def _build_rag_chain(self):
        # Настройка 4-битного квантования
        bnb_conf = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        tok = AutoTokenizer.from_pretrained(self.llm_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            self.llm_id, 
            device_map="auto", 
            torch_dtype=torch.float16,
            quantization_config=bnb_conf, 
            trust_remote_code=True
        )

        pipe = pipeline(
            "text-generation", 
            model=model, 
            tokenizer=tok,
            max_new_tokens=256, 
            temperature=0.1, 
            top_p=0.9, 
            repetition_penalty=1.1
        )

        llm = HuggingFacePipeline(pipeline=pipe)

        tmpl = """Используй только предоставленный контекст для ответа. Если в тексте нет информации, скажи, что не знаешь.
Отвечай на русском языке.

Контекст: {context}
Вопрос: {question}
Ответ:"""

        prompt = PromptTemplate.from_template(tmpl)
        fmt_docs = lambda docs: "\n\n".join(d.page_content for d in docs)

        # Цепочка: получение контекста -> промпт -> модель -> парсинг
        self.rag_chain = (
            {"context": self.retriever | fmt_docs, "question": RunnablePassthrough()}
            | prompt 
            | llm 
            | StrOutputParser()
        )

    def ask(self, question: str):
        if not self.rag_chain: return "Система RAG не инициализирована."
        try:
            raw_answer = self.rag_chain.invoke(question)
            # Очистка ответа от технических тегов
            return raw_answer.split("Ответ:")[-1].strip() if "Ответ:" in raw_answer else raw_answer.strip()
        except Exception as e:
            return f"Ошибка при генерации: {e}"

# ---------------- ИНИЦИАЛИЗАЦИЯ ----------------
print("[*] Инициализация системы...")
chunks = prepare_data(DOCUMENT_DIR)
if not chunks:
    # Заглушка, если папка пуста
    from langchain_core.documents import Document
    chunks = [Document(page_content="Файлы PDF не найдены в папке data. Пожалуйста, добавьте документы.", metadata={})]

vs, emb = create_vector_store(chunks, EMBEDDING_MODEL_NAME)
rag = RAGSystem(vs, emb, LLM_MODEL_ID)
rag._build_rag_chain()

# ---------------- ФУНКЦИЯ ДЛЯ GRADIO ----------------

def respond(message, chat_history):
    """
    chat_history - это список словарей в формате:
    [{"role": "user", "content": "вопрос"}, {"role": "assistant", "content": "ответ"}]
    """
    if not message:
        return "", chat_history

    # Получаем ответ от системы
    bot_message = rag.ask(message)

    # Добавляем новое сообщение пользователя и ответ ассистента
    chat_history.append({"role": "user", "content": message})
    chat_history.append({"role": "assistant", "content": bot_message})

    # Возвращаем пустую строку (очистка ввода) и обновленную историю
    return "", chat_history

# ---------------- ИНТЕРФЕЙС ----------------

with gr.Blocks() as demo:
    gr.Markdown("# 📑 PDF-RAG Система")

    # Chatbot с новым форматом данных
    chatbot = gr.Chatbot(label="Чат по документам") 
    msg = gr.Textbox(label="Введите вопрос", placeholder="О чем этот документ?")

    with gr.Row():
        submit_btn = gr.Button("Отправить", variant="primary")
        clear_btn = gr.Button("Очистить")

    # Настраиваем события
    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    submit_btn.click(respond, [msg, chatbot], [msg, chatbot])
    clear_btn.click(lambda: [], None, chatbot, queue=False)

if __name__ == "__main__":
    # Запуск
    demo.launch(server_name="0.0.0.0", server_port=7860)
