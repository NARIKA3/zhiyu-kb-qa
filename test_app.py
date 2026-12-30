import io
import tempfile
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
import docx, pymupdf, openpyxl

class Integration(unittest.TestCase):
    def test_generation(self):
        """使用固定的模拟响应测试引用和回退，不访问外部服务。"""
        from answer import answer
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        hits = [dict(name="员工手册.txt",location="段落 1",text="年假需提前 3 个工作日申请。")]
        fake = FakeListChatModel(responses=["请提前 3 个工作日申请。[1]", "年假申请[2]", "资料不足"])
        with patch.dict(os.environ, KB_API_KEY="test", KB_BASE_URL="http://localhost", KB_MODEL="test"), \
                patch("langchain_openai.ChatOpenAI",return_value=fake) as llm:
            self.assertEqual(answer("年假",hits)["mode"],"模型生成")
            self.assertIn("本地摘录",answer("年假",hits)["mode"])
            self.assertFalse(answer("年假",hits)["sources"])
            llm.side_effect = TimeoutError()
            self.assertIn("本地摘录",answer("年假",hits)["mode"])

    def test_flow(self):
        import main
        from knowledge import connect
        # Windows 上 Chroma 会保持文件句柄，测试使用独立目录。
        with patch.object(main,"db",connect(tempfile.mkdtemp())), patch.dict(os.environ,KB_API_KEY=""):
            c = TestClient(main.app)
            def ask(q):
                result = c.post("/api/ask",json={"question":q}).json()
                print(q,result)
                return result
            def send(name,data,status=201):
                res = c.post("/api/files",files={"file":(name,data)})
                self.assertEqual(res.status_code,status,res.text)
                return res.json()
            self.assertFalse(ask("如何请假")["sources"])
            for p in Path("示例").glob("*.txt"):
                send(p.name,p.read_bytes())
                send(p.name,p.read_bytes(),409)
            send("empty.txt",b"",400)
            send("bad.pdf",b"invalid",400)
            vacation = ask("年假怎么申请？")
            self.assertIn("3 个工作日",vacation["answer"])
            self.assertEqual(vacation["sources"][0]["location"],"段落 1")
            self.assertEqual(vacation["sources"][0]["name"],"员工手册.txt")
            self.assertIn("10 个工作日",ask("差旅报销需要哪些材料？")["answer"])
            self.assertFalse(ask("如何制作草莓蛋糕？")["sources"])
            pdf = pymupdf.open()
            pdf.new_page().insert_text((50,60),"Office code is PK123")
            send("office.pdf",pdf.tobytes())
            doc = docx.Document()
            doc.add_paragraph("设备报修请拨打分机 8802")
            buf = io.BytesIO()
            doc.save(buf)
            send("设备.docx",buf.getvalue())
            book = openpyxl.Workbook()
            book.active.append(["部门","电话"])
            book.active.append(["行政部","12345"])
            buf = io.BytesIO()
            book.save(buf)
            send("通讯录.xlsx",buf.getvalue())
            self.assertIn("12345",ask("行政部电话")["answer"])
            self.assertIn("8802",ask("设备报修")["answer"])
            self.assertIn("PK123",ask("Office code")["answer"])
            library = c.get("/api/files").json()
            self.assertEqual(len(library),5)
            for item in library:
                c.delete("/api/files/"+item["id"])
            self.assertFalse(c.get("/api/files").json())

if __name__=="__main__":
    unittest.main()

