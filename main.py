import sys
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

LLM_BASE_URL = "http://localhost:1234/v1"
LLM_API_KEY = "not-needed"
LLM_MODEL = "qwen/qwen3-4b-2507"

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-large"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

PDF_FOLDER = Path("files")
VECTORSTORE_PATH = Path("vectorstore")


def load_all_pdfs(folder: Path) -> list:
    if not folder.exists():
        print(f"Папка '{folder}' не найдена. Создайте её и поместите PDF-файлы.")
        sys.exit(1)
    documents = []
    pdf_files = list(folder.glob("*.pdf"))
    if not pdf_files:
        print(f"В папке '{folder}' нет PDF-файлов.")
        sys.exit(1)
    print(f"Найдено PDF-файлов: {len(pdf_files)}")
    for pdf_path in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_path))
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = pdf_path.name
            documents.extend(docs)
            print(f"  Загружен: {pdf_path.name} ({len(docs)} страниц)")
        except Exception as e:
            print(f"  Ошибка при загрузке {pdf_path.name}: {e}")
    return documents

def create_or_load_vectorstore(documents, embeddings, store_path: Path):
    if store_path.exists() and (store_path / "index.faiss").exists():
        print("Загружаем существующий векторный индекс...")
        vs = FAISS.load_local(str(store_path), embeddings, allow_dangerous_deserialization=True)
    else:
        print("Создаём новый векторный индекс...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        print(f"Документы разбиты на {len(chunks)} фрагментов.")
        vs = FAISS.from_documents(chunks, embeddings)
        store_path.mkdir(parents=True, exist_ok=True)
        vs.save_local(str(store_path))
        print(f"Индекс сохранён в {store_path.resolve()}")
    return vs

def initialize_rag_chain():
    print("Инициализация локальной модели эмбеддингов...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    docs = load_all_pdfs(PDF_FOLDER)
    vectorstore = create_or_load_vectorstore(docs, embeddings, VECTORSTORE_PATH)

    print("Подключение к LM Studio (генеративная модель)...")
    llm = ChatOpenAI(
        model=LLM_MODEL,
        openai_api_base=LLM_BASE_URL,
        openai_api_key=LLM_API_KEY,
        temperature=0.1,
        max_tokens=1024
    )

    prompt_template = """
Ты — помощник учёного. Отвечай на вопросы, используя ТОЛЬКО информацию из предоставленного контекста.
Если ответ не может быть найден в контексте, скажи: "Информация не найдена в загруженных документах".
Не придумывай факты.

Контекст:
{context}

Вопрос: {question}
Ответ (на русском):"""

    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    print("Инициализация завершена.\n")
    return qa_chain

def main():
    print("=" * 50)
    print("ИИ-Агент «Помощник учёного» (RAG + LLM)")
    print("=" * 50 + "\n")
    try:
        qa_chain = initialize_rag_chain()
    except Exception as e:
        print(f"Критическая ошибка инициализации: {e}")
        sys.exit(1)

    print("Готово! Задайте вопрос по загруженным документам.")
    print("Для выхода введите 'exit', 'выход' или нажмите Ctrl+C.\n")

    while True:
        try:
            query = input("Ваш вопрос: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nЗавершение работы.")
            break

        if query.lower() in ("exit", "выход", "quit"):
            print("До свидания!")
            break
        if not query:
            continue

        print("⏳ Анализирую документы...")
        try:
            result = qa_chain.invoke({"query": query})
            answer = result["result"]
            sources = set(doc.metadata["source"] for doc in result["source_documents"])
            print(f"\nОтвет: {answer}")
            print(f"Источники: {', '.join(sources)}\n")
        except Exception as e:
            print(f"Ошибка при обработке запроса: {e}\n")

if __name__ == "__main__":
    main()