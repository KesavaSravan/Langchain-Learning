# Module 14: Multimodal LLMs & Vision

Modern AI applications extend beyond plain text. Multimodal vision models can perceive images, charts, receipts, architecture diagrams, and scanned PDFs directly. This module covers using Groq's high-speed Vision models (`llama-3.2-11b-vision-preview` / `llama-3.2-90b-vision-preview`) with LangChain.

## 📝 Contents

### Vision & Multimodal Reasoning
- **`01_image_understanding.py`**: Sending image URLs and image data to Groq Vision models using multimodal `HumanMessage` structures.
- **`02_receipt_ocr_extractor.py`**: Extracting typed financial receipts, vendor names, and line items directly from images into Pydantic models.
- **`03_visual_diagram_qa.py`**: Analyzing system architectures, flowcharts, and technical data visualization dashboards.

## 🏋️ Exercises

- **`Exercises/01_Smart_Expense_Auditor.py`**: Build an automated corporate expense auditor that inspects receipts, calculates totals, and automatically flags policy violations (e.g. over-budget amounts or unauthorized items).

## 🚀 Key Takeaways
1. **Multimodal Payload Format**: Pass images in the `content` list as `{"type": "image_url", "image_url": {"url": "..."}}`.
2. **Vision + Structured Output**: Combine `.with_structured_output()` with vision models to turn messy physical images into clean database records.
3. **Groq Speed on Vision**: Groq enables near-instant OCR and visual analysis compared to traditional heavyweight OCR engines.
