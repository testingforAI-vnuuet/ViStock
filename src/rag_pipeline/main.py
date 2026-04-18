from config import Config
from client import Client
from chunking import process_data
from retrieval import retrieve
from generation import generate_response
from typing import List, Dict


def initialize_system(config: Config) -> Client:
    """
    Khởi tạo hệ thống RAG
    
    Args:
        config: Đối tượng cấu hình
        
    Returns:
        Client object đã được kết nối
    """
    # Tạo client để kết nối với Weaviate
    client = Client(config)
    
    # Kiểm tra kết nối
    if client.is_ready:
        print("Kết nối Weaviate thành công")
    else:
        print("Lỗi kết nối Weaviate")
        return None
    
    return client


def create_knowledge_base(client: Client, config: Config, corpus_path: str) -> bool:
    """
    Xây dựng cơ sở tri thức từ tài liệu
    
    Args:
        client: Client Weaviate
        config: Cấu hình hệ thống
        corpus_path: Đường dẫn tới thư mục chứa tài liệu
        
    Returns:
        True nếu thành công, False nếu thất bại
    """
    try:
        print(f"\n📚 Đang xử lý tài liệu từ: {corpus_path}")
        
        # Bước 1: Chia nhỏ tài liệu (Chunking)
        print("   • Chia nhỏ tài liệu...")
        chunks = process_data(corpus_path)
        print(f"Tạo {len(chunks)} đoạn từ tài liệu")
        
        # Bước 2: Tạo schema trong Weaviate
        print("Tạo schema trong database...")
        client.create_schema(config.cluster_name)
        print("Schema được tạo thành công")
        
        # Bước 3: Tải dữ liệu lên Weaviate
        print("Tải dữ liệu lên Weaviate...")
        client.upload_data(config, chunks, config.cluster_name)
        print(f"Tải {len(chunks)} chunks thành công")
        
        return True
        
    except Exception as e:
        print(f"Lỗi: {str(e)}")
        return False


def answer_query(
    client: Client,
    config: Config,
    query: str,
    top_k: int = 5
) -> Dict:
    """
    Trả lời câu hỏi sử dụng RAG pipeline
    
    Args:
        client: Client Weaviate
        config: Cấu hình hệ thống
        query: Câu hỏi từ người dùng
        top_k: Số lượng tài liệu hàng đầu cần truy xuất
        
    Returns:
        Dictionary chứa câu hỏi, tài liệu truy xuất, và phản hồi
    """
    try:
        print(f"\nCâu hỏi: {query}\n")
        
        # Bước 1: Truy xuất tài liệu liên quan
        print("   • Truy xuất tài liệu...")
        retrieved_docs = retrieve(
            query=query,
            client=client,
            config=config,
            top_k=top_k
        )
        print(f"   ✓ Truy xuất {len(retrieved_docs)} tài liệu hàng đầu")
        
        # Bước 2: Tạo phản hồi
        print("Tạo phản hồi...")
        response = generate_response(query, retrieved_docs, config)
        print("Phản hồi được tạo thành công")
        
        # Trả về kết quả
        return {
            "query": query,
            "retrieved_docs": retrieved_docs,
            "response": response
        }
        
    except Exception as e:
        print(f"Lỗi: {str(e)}")
        return {
            "query": query,
            "error": str(e)
        }


def display_results(results: Dict):
    """
    Hiển thị kết quả truy vấn
    
    Args:
        results: Từ điển chứa kết quả
    """
    if "error" in results:
        print(f"\nLỗi: {results['error']}")
        return
    
    print("\n" + "="*80)
    print(f"PHẢN HỒI:\n{results['response']}")
    print("="*80)
    
    if results.get("retrieved_docs"):
        print(f"\nTÀI LIỆU THAM KHẢO ({len(results['retrieved_docs'])} kết quả):")
        for i, doc in enumerate(results["retrieved_docs"], 1):
            print(f"\n[{i}] Độ liên quan: {doc.get('score', 0):.2%}")
            print(f"{doc.get('content', '')[:200]}...")


def main():
    print("ViSecRAG\n")
    
    # Bước 1: Khởi tạo cấu hình
    print("Khởi tạo cấu hình...")
    config = Config()
    print("   ✓ Cấu hình tải thành công\n")
    
    # Bước 2: Khởi tạo kết nối
    print("Khởi tạo kết nối...")
    client = initialize_system(config)
    if not client:
        print("Không thể khởi động hệ thống!")
        return
    print()
    
    # Bước 3: Xây dựng cơ sở tri thức (tùy chọn)
    corpus_path = "path/to/corpus"  # Thay đổi đường dẫn tới tài liệu của bạn
    print("Xây dựng cơ sở tri thức...")
    # create_knowledge_base(client, config, corpus_path)
    print("Bỏ qua (database đã được tạo)")
    
    # Bước 4: Trả lời câu hỏi
    print("\nTrả lời câu hỏi...\n")
    
    # Ví dụ các câu hỏi
    queries = [
        "Bảo mật thông tin là gì?",
        "Cách bảo vệ dữ liệu cá nhân?"
    ]
    
    for query in queries:
        results = answer_query(client, config, query, top_k=3)
        display_results(results)
        print()


if __name__ == "__main__":
    main()



