import os
import re
from fpdf import FPDF

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")


def _find_ttf_font():
    """Tìm font hỗ trợ tiếng Việt trên Windows."""
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _strip_markdown(text):
    """Loại bỏ markdown formatting để hiển thị thuần text trong PDF."""
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)  # bold
    text = re.sub(r'\*(.+?)\*', r'\1', text)        # italic
    text = re.sub(r'`(.+?)`', r'\1', text)           # inline code
    text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)  # headers
    text = re.sub(r'^---+$', '─' * 40, text, flags=re.MULTILINE)  # horizontal rule
    text = re.sub(r'^\s*[-*]\s+', '  • ', text, flags=re.MULTILINE)  # bullet
    return text


def export_report_pdf(episode_id, markdown_text, metadata=None):
    """Xuất báo cáo markdown thành file PDF.

    Args:
        episode_id: Mã ca khám (EP-XXXX)
        markdown_text: Nội dung báo cáo dạng markdown từ LLM
        metadata: dict chứa thông tin bệnh nhân (optional)

    Returns:
        Đường dẫn file PDF đã tạo, hoặc None nếu lỗi
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    pdf_path = os.path.join(REPORTS_DIR, f"{episode_id}.pdf")

    font_path = _find_ttf_font()
    if font_path is None:
        print("[!] Không tìm thấy font TTF trên Windows")
        return None

    try:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=20)
        pdf.add_page()

        # Đăng ký font Unicode
        pdf.add_font("VNFont", "", font_path, uni=True)
        pdf.add_font("VNFont", "B", font_path, uni=True)

        # Header
        pdf.set_font("VNFont", "B", 16)
        pdf.cell(0, 12, "BAO CAO HOI CHAN Y KHOA", align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)

        pdf.set_font("VNFont", "", 9)
        pdf.cell(0, 6, f"Ma ho so: {episode_id}", align="R", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(6)

        # Metadata nếu có
        if metadata:
            pdf.set_font("VNFont", "B", 10)
            pdf.cell(0, 7, "THONG TIN BENH NHAN", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("VNFont", "", 10)
            for key, val in metadata.items():
                pdf.cell(0, 6, f"  {key}: {val}", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(4)

        # Nội dung báo cáo
        pdf.set_draw_color(0, 102, 153)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(4)

        clean_text = _strip_markdown(markdown_text)
        pdf.set_font("VNFont", "", 10)

        for line in clean_text.split('\n'):
            line = line.rstrip()
            if not line:
                pdf.ln(4)
                continue

            # Dòng tiêu đề (viết hoa hoặc có dấu ─)
            if line.isupper() or line.startswith('─'):
                pdf.set_font("VNFont", "B", 11)
                pdf.multi_cell(0, 6, line)
                pdf.set_font("VNFont", "", 10)
            else:
                pdf.multi_cell(0, 6, line)

        # Footer
        pdf.ln(10)
        pdf.set_draw_color(0, 102, 153)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(4)
        pdf.set_font("VNFont", "", 8)
        pdf.cell(0, 5, "Bao cao sinh tu dong boi he thong AI CDS. Can bac si rao soat truoc khi su dung.",
                 align="C", new_x="LMARGIN", new_y="NEXT")

        pdf.output(pdf_path)
        return pdf_path

    except Exception as e:
        print(f"[!] Loi xuat PDF: {e}")
        return None


def read_report_pdf_path(episode_id):
    """Kiểm tra file PDF đã tồn tại cho episode_id chưa."""
    path = os.path.join(REPORTS_DIR, f"{episode_id}.pdf")
    return path if os.path.exists(path) else None
