from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import pymupdf
import docx
import openpyxl
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=380, chunk_overlap=60,
    separators=["\n\n", "\n", "。", "；", "，", " ", ""])


def sections(name, data):
    ext = Path(name).suffix.lower()
    stream = BytesIO(data)
    if ext in (".docx", ".xlsx"):
        with ZipFile(stream) as z:
            if sum(i.file_size for i in z.infolist()) > 50*1024**2:
                raise ValueError("解压后超过 50 MB")
        stream.seek(0)
    if ext == ".pdf":
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            for i, page in enumerate(pdf, 1):
                yield f"第 {i} 页", page.get_text(sort=True)
    elif ext == ".docx":
        doc = docx.Document(stream)
        for i, p in enumerate(doc.paragraphs, 1):
            yield f"段落 {i}", p.text
        for i, table in enumerate(doc.tables, 1):
            for j, row in enumerate(table.rows, 1):
                yield f"表 {i} 第 {j} 行", " | ".join(c.text for c in row.cells)
    elif ext == ".xlsx":
        book = openpyxl.load_workbook(stream, read_only=True, data_only=True)
        try:
            for sheet in book:
                rows = sheet.iter_rows(values_only=True)
                header = next(rows, ())
                for i, row in enumerate(rows, 2):
                    yield f"{sheet.title} · 第 {i} 行", " | ".join(
                        f"{h or '字段'}={v}" for h,v in zip(header,row) if v is not None)
        finally:
            book.close()
    elif ext == ".txt":
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = data.decode("gb18030")
        if "\x00" in content:
            raise ValueError("请上传纯文本")
        for i, paragraph in enumerate(content.replace("\r\n","\n").split("\n\n"),1):
            yield f"段落 {i}", paragraph
    else:
        raise ValueError("仅支持 PDF、DOCX、XLSX、TXT")


def chunks(name, data):
    result = []
    for loc, content in sections(name,data):
        for i, part in enumerate(splitter.split_text(content),1):
            result.append((loc if i==1 else f"{loc} · 片段 {i}", part))
            if len(result)>1200:
                raise ValueError("超过 1200 个片段，请拆分上传")
    if not result:
        raise ValueError("没有可索引文字，请检查内容或先对扫描件做 OCR")
    return result
