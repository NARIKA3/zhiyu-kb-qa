import hashlib
import os
from threading import RLock
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from ingest import chunks
from knowledge import connect, embed, search
from answer import answer

app = FastAPI(title="知屿 · 企业知识库")
db = connect(os.getenv("KB_DATA","data"))
lock = RLock()


@app.get("/")
def index():
    return FileResponse("index.html")


@app.get("/api/files")
def files():
    with lock:
        records = db.get(include=["metadatas"])["metadatas"]
    library = {}
    for m in records:
        library.setdefault(m["file"],dict(id=m["file"],name=m["name"],count=0))["count"] += 1
    return list(library.values())


@app.post("/api/files",status_code=201)
def upload(file: UploadFile):
    data = file.file.read(10*1024**2+1)
    if len(data)>10*1024**2:
        raise HTTPException(413,"文件超过 10 MB")
    uid = hashlib.sha256(data).hexdigest()
    name = (file.filename or "").replace("\\","/").split("/")[-1]
    with lock:
        if db.get(where={"file":uid},limit=1)["ids"]:
            raise HTTPException(409,"相同内容已入库")
        try:
            parts = chunks(name,data)
        except ValueError as exc:
            raise HTTPException(400,str(exc))
        except Exception:
            raise HTTPException(400,"解析失败，请检查格式、编码或加密状态")
        texts = [part for _,part in parts]
        vectors = []
        for i in range(0,len(texts),16):
            vectors.extend(embed(texts[i:i+16]))
        db.add(ids=[f"{uid}-{i}" for i in range(len(parts))],documents=texts,
               embeddings=vectors,metadatas=[dict(file=uid,name=name,location=loc) for loc,_ in parts])
    return dict(id=uid,name=name,count=len(parts))


@app.delete("/api/files/{uid}")
def remove(uid:str):
    with lock:
        db.delete(where={"file":uid})
    return {"ok":True}


class Question(BaseModel):
    question:str = Field(min_length=1,max_length=400)
    scope:str|None = None


@app.post("/api/ask")
def ask(query:Question):
    q = query.question.strip()
    if not q:
        raise HTTPException(400,"请输入问题")
    with lock:
        hits = search(db,q,query.scope)
    return answer(q,hits)

