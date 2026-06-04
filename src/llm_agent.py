import os
from dotenv import load_dotenv  # <-- Thêm thư viện đọc .env
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from datetime import datetime

# Nạp các biến từ file .env vào hệ thống ngay khi file này chạy
load_dotenv()

class MedicalRAGAgent:
    def __init__(self, knowledge_dir="knowledge_base"):
        self.knowledge_dir = knowledge_dir
        self.vectorstore = None
        self.retriever = None
        self.llm = None
        self.status = "Chưa khởi tạo"

    def initialize(self):
        # 1. Lấy Key và URL từ file .env một cách an toàn
        api_key = os.getenv("MIMO_API_KEY") 
        base_url = os.getenv("MIMO_BASE_URL", "https://api.xiaomimimo.com/v1")

        if not api_key:
            self.status = "Thiếu MIMO_API_KEY trong file .env"
            return False
        
        try:
            if not os.path.exists(self.knowledge_dir):
                os.makedirs(self.knowledge_dir)

            # Nạp tài liệu
            loader = DirectoryLoader(self.knowledge_dir, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})       
            raw_docs = loader.load()
            
            # 2. SỬA LỖI VÀ TỐI ƯU HÓA QUÁ TRÌNH PHÂN LOẠI TÀI LIỆU
            for doc in raw_docs:
                fname = os.path.basename(doc.metadata.get('source', '')).lower()
                content = doc.page_content.lower() # Lấy thêm nội dung để phân loại chắc chắn hơn
                
                # Logic mới: Quét từ khóa trong cả tên file VÀ nội dung file
                # Dựa vào dữ liệu thực tế: có các từ khóa như 'wbc', 'crp', 'ai system'[cite: 4, 5]
                if 'lab' in fname or 'wbc' in content or 'crp' in content: 
                    doc.metadata['doc_type'] = 'Tiêu chuẩn Xét nghiệm'
                elif 'policy' in fname or 'ai system' in content: 
                    doc.metadata['doc_type'] = 'Quy định/Chính sách'
                else: 
                    doc.metadata['doc_type'] = 'Phác đồ Điều trị'

            # 3. Cắt nhỏ văn bản (Chunking)
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            splits = text_splitter.split_documents(raw_docs)
            
            # 4. Nhúng vector (Embedding)
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            self.vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
            self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4}) 
            
            # 5. KHỞI TẠO MÔ HÌNH XIAOMI MIMO 
            self.llm = ChatOpenAI(
                model="mimo-v2.5-pro", 
                temperature=0.1,
                api_key=api_key,
                base_url=base_url # Dùng đường dẫn đã lấy từ .env
            )
            
            self.status = "OK"
            return True
            
        except Exception as e:
            self.status = f"Lỗi hệ thống RAG: {str(e)}"
            return False

    def generate_report(self, episode_id, age, gender, wbc, crp, prob_pneumonia, uncertainty_flag):
        if self.status != "OK": return f"**Lỗi RAG:** {self.status}"
        
        current_time = datetime.now().strftime("%H:%M - %d/%m/%Y")
        
        query = f"Hướng dẫn xử trí cho bệnh nhi {age} tuổi, xét nghiệm WBC {wbc}, CRP {crp}, AI dự đoán viêm phổi {prob_pneumonia}%"
        docs = self.retriever.invoke(query)
        context = "\n".join([f"[{doc.metadata.get('doc_type', 'Nguồn')}] {doc.page_content}" for doc in docs])
        
        prompt_template = """
        BẠN LÀ TRỢ LÝ Y KHOA (CDS) CHUYÊN NGHIỆP. 
        Nhiệm vụ: Lập BẢN NHÁP báo cáo hội chẩn dựa trên bằng chứng nội bộ. Bắt buộc giữ nguyên định dạng phần tiêu đề.

        **BẢN NHÁP BÁO CÁO HỘI CHẨN DỰA TRÊN BẰNG CHỨNG NỘI BỘ**
        
        - **Mã hồ sơ:** {episode_id}
        - **Bệnh nhân:** {gender}, {age} tuổi
        - **Ngày lập phác thảo:** {current_time}

        ---

        [HỒ SƠ LÂM SÀNG]
        - Bạch cầu (WBC): {wbc} x10^9/L | CRP: {crp} mg/L
        - AI chẩn đoán: {prob_pneumonia}% (Uncertainty: {uncertainty_flag})

        [DỮ LIỆU THAM CHIẾU NỘI BỘ]
        {context}

        [QUY TẮC BẮT BUỘC]
        1. TÍNH CÔNG BẰNG: Đánh giá xem chỉ số lâm sàng có phù hợp với độ tuổi trẻ em không.
        2. GIẢI THÍCH: Giải thích lý do AI dự đoán mức độ này dựa trên xét nghiệm và tri thức.
        3. GIỚI HẠN: Nếu kết quả rơi vào vùng ranh giới (Uncertainty), phải yêu cầu bác sĩ rà soát phim X-quang.
        4. CHỈ DÙNG THÔNG TIN TRONG THAM CHIẾU. Nếu thiếu, ghi "Không đủ dữ liệu phác đồ nội bộ".

        [CẤU TRÚC BÁO CÁO]
        - Nhận định xét nghiệm & Lâm sàng.
        - Phân tích kết quả AI.
        - Khuyến nghị hướng xử trí tiếp theo (Dẫn nguồn nội bộ).
        - Tuyên bố miễn trừ trách nhiệm & Chính sách (Policy).
        """
        
        prompt = PromptTemplate.from_template(prompt_template)
        
        # Đã thêm current_time=current_time vào đây để nó truyền ngày giờ vào prompt
        formatted_prompt = prompt.format(
            episode_id=episode_id, age=age, gender=gender, current_time=current_time, 
            wbc=wbc, crp=crp, prob_pneumonia=f"{prob_pneumonia:.2f}", 
            uncertainty_flag=uncertainty_flag, context=context
        )
        
        try:
            response = self.llm.invoke(formatted_prompt)
            footer = f"\n\n---\n*Báo cáo sinh bởi hệ thống MiMo-V2.5-Pro. Episode ID: {episode_id}*"
            return response.content + footer
        except Exception as e:
            return f"**Lỗi xử lý ngôn ngữ:** {str(e)}"