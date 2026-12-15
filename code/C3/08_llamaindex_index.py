from llama_index.core import Document, VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 1. 示例文本和嵌入模型
texts = [
    "张三是法外狂徒",
    "FAISS是一个用于高效相似性搜索和密集向量聚类的库。",
    "LangChain是一个用于开发由语言模型驱动的应用程序的框架。"
]
documents = [Document(text=t) for t in texts]
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")

# 2. 创建索引并保存到本地
index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)

local_storage_path = "./storage"
index.storage_context.persist(persist_dir=local_storage_path)

print(f"LlamaIndex index has been saved to {local_storage_path}")

# 3. 加载索引并执行查询
# 加载时需指定相同的嵌入模型
storage_context = StorageContext.from_defaults(persist_dir=local_storage_path)
loaded_index = load_index_from_storage(storage_context, embed_model=embed_model)

# 执行相似性搜索
query = "FAISS是做什么的？"
retriever = loaded_index.as_retriever(similarity_top_k=1)
results = retriever.retrieve(query)

print(f"\n查询: '{query}'")
print("相似度最高的文档:")
for node in results:
    print(f"- {node.text}")
