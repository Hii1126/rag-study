# from unstructured.partition.auto import partition
from unstructured.partition.pdf import partition_pdf

# PDF文件路径
pdf_path = "../../data/C2/pdf/rag.pdf"

# 使用Unstructured加载并解析PDF文档
# elements = partition(
#     filename=pdf_path,
#     content_type="application/pdf"

# filename: 文档文件路径，支持本地文件路径；
# content_type: 可选参数，指定MIME类型（如"application/pdf"），可绕过自动文件类型检测；
# file: 可选参数，文件对象，与 filename 二选一使用；
# url: 可选参数，远程文档 URL，支持直接处理网络文档；
# include_page_breaks: 布尔值，是否在输出中包含页面分隔符；
# strategy: 处理策略，可选 "auto"、"fast"、"hi_res" 等；
# encoding: 文本编码格式，默认自动检测。
# )
elements = partition_pdf(
    filename=pdf_path,
    content_type="application/pdf",
    strategy="hi_res"

)

# 打印解析结果
print(f"解析完成: {len(elements)} 个元素, {sum(len(str(e)) for e in elements)} 字符")

# 统计元素类型
from collections import Counter
types = Counter(e.category for e in elements)
print(f"元素类型: {dict(types)}")

# 显示所有元素
print("\n所有元素:")
for i, element in enumerate(elements, 1):
    print(f"Element {i} ({element.category}):")
    print(element)
    print("=" * 60)