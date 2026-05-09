from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

def create_sample_pdf():
    """Create a sample PDF for testing"""
    c = canvas.Canvas("sample.pdf", pagesize=letter)
    
    # Page 1
    c.drawString(100, 750, "LangChain Tutorial - Page 1")
    c.drawString(100, 700, "")
    c.drawString(100, 680, "What is LangChain?")
    c.drawString(100, 660, "LangChain is a framework for developing applications")
    c.drawString(100, 640, "powered by language models.")
    c.showPage()
    
    # Page 2
    c.drawString(100, 750, "LangChain Tutorial - Page 2")
    c.drawString(100, 700, "")
    c.drawString(100, 680, "Key Features:")
    c.drawString(100, 660, "- Document Loaders")
    c.drawString(100, 640, "- Text Splitters")
    c.drawString(100, 620, "- Vector Stores")
    c.showPage()
    
    c.save()
    print("✓ Created sample.pdf")

if __name__ == "__main__":
    # Install reportlab first
    # pip install reportlab
    create_sample_pdf()