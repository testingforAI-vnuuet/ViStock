from typing import List, Dict, Optional
from config import Config


class Generator:
    """
    Generator class - Tạo phản hồi sử dụng mô hình ngôn ngữ lớn
    """

    def __init__(self, config: Config):
        """
        Khởi tạo Generator
        
        Args:
            config: Đối tượng Config chứa cấu hình hệ thống
        """
        self.config = config
        self.model_name = config.generation_model
        self.max_tokens = getattr(config, 'max_tokens', 512)
        self.temperature = getattr(config, 'temperature', 0.7)

    def generate(
        self,
        query: str,
        retrieved_docs: List[Dict[str, str]],
        top_k: int = 3
    ) -> str:
        """
        Tạo phản hồi dựa trên câu hỏi và tài liệu truy xuất
        
        Args:
            query: Câu hỏi từ người dùng
            retrieved_docs: Danh sách tài liệu đã truy xuất (top-k results)
            top_k: Số lượng tài liệu hàng đầu cần sử dụng
            
        Returns:
            Phản hồi được tạo bởi mô hình
        """
        try:
            # Xây dựng context từ tài liệu truy xuất
            context = self._build_context(retrieved_docs, top_k)
            
            # Tạo prompt cho mô hình
            prompt = self._create_prompt(query, context)
            
            # Gọi mô hình LLM để tạo phản hồi
            response = self._call_llm(prompt)
            
            return response
            
        except Exception as e:
            print(f"Error generating response: {str(e)}")
            return "Xin lỗi, tôi không thể tạo phản hồi cho câu hỏi này."

    def _build_context(
        self,
        retrieved_docs: List[Dict[str, str]],
        top_k: int
    ) -> str:
        """
        Xây dựng context từ các tài liệu truy xuất
        
        Args:
            retrieved_docs: Danh sách tài liệu truy xuất
            top_k: Số lượng tài liệu hàng đầu
            
        Returns:
            Context string được sắp xếp
        """
        context_parts = []
        
        for i, doc in enumerate(retrieved_docs[:top_k], 1):
            content = doc.get('content', '')
            score = doc.get('score', 0)
            
            context_parts.append(
                f"[Tài liệu {i}] (Độ liên quan: {score:.2f})\n{content}"
            )
        
        return "\n\n".join(context_parts)

    def _create_prompt(self, query: str, context: str) -> str:
        """
        Tạo prompt cho mô hình LLM
        
        Args:
            query: Câu hỏi người dùng
            context: Context từ tài liệu truy xuất
            
        Returns:
            Prompt string hoàn chỉnh
        """
        prompt = f"""Dựa trên thông tin sau, hãy trả lời câu hỏi một cách chính xác và ngắn gọn.

THÔNG TIN:
{context}

CÂU HỎI: {query}

TRẢ LỜI:"""
        
        return prompt

    def _call_llm(self, prompt: str) -> str:
        """
        Gọi mô hình LLM để tạo phản hồi
        
        Args:
            prompt: Prompt để gửi tới mô hình
            
        Returns:
            Phản hồi từ mô hình
        """
        # Placeholder cho việc gọi LLM
        # Trong thực tế, đây sẽ là gọi tới OpenAI API, Hugging Face, hoặc mô hình local
        try:
            # Ví dụ: sử dụng OpenAI API
            # response = openai.ChatCompletion.create(
            #     model="gpt-3.5-turbo",
            #     messages=[{"role": "user", "content": prompt}],
            #     max_tokens=self.max_tokens,
            #     temperature=self.temperature
            # )
            # return response.choices[0].message.content
            
            # Placeholder response
            return "Đây là phản hồi mẫu dựa trên tài liệu truy xuất."
            
        except Exception as e:
            print(f"Error calling LLM: {str(e)}")
            return "Lỗi khi gọi mô hình ngôn ngữ."


def generate_response(
    query: str,
    retrieved_docs: List[Dict[str, str]],
    config: Config
) -> str:
    """
    Hàm tiện ích để tạo phản hồi
    
    Args:
        query: Câu hỏi người dùng
        retrieved_docs: Tài liệu truy xuất
        config: Cấu hình hệ thống
        
    Returns:
        Phản hồi được tạo
    """
    generator = Generator(config)
    return generator.generate(query, retrieved_docs)
