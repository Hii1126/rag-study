from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

loader = TextLoader("../../data/C2/txt/蜂医.txt", encoding="utf-8")
docs = loader.load()
print(f"文档总字符数: {len(docs[0].page_content)}")
print(f"文档开头: {docs[0].page_content[:50]}")
print(f"文档结尾: {docs[0].page_content[-50:]}")
print()

# CharacterTextSplitter
splitter1 = CharacterTextSplitter(chunk_size=200, chunk_overlap=10)
chunks1 = splitter1.split_documents(docs)
print(f"=== CharacterTextSplitter: {len(chunks1)} 块 ===")
for i, c in enumerate(chunks1):
    print(f"  块{i+1}: 长度={len(c.page_content)}, 开头={c.page_content[:25]}... | 结尾=...{c.page_content[-25:]}")

print()

# RecursiveCharacterTextSplitter
splitter2 = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", "。", "，", " ", ""],
    chunk_size=200,
    chunk_overlap=10
)
chunks2 = splitter2.split_documents(docs)
print(f"=== RecursiveCharacterTextSplitter: {len(chunks2)} 块 ===")
for i, c in enumerate(chunks2):
    print(f"  块{i+1}: 长度={len(c.page_content)}, 开头={c.page_content[:25]}... | 结尾=...{c.page_content[-25:]}")
