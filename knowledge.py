import re
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
import chromadb
from chromadb.config import Settings

tokenizer = Tokenizer.from_file("models/tokenizer.json")
tokenizer.enable_truncation(max_length=512)
tokenizer.enable_padding()
options = ort.SessionOptions()
options.intra_op_num_threads = 4
model = ort.InferenceSession("models/model_quantized.onnx", options, providers=["CPUExecutionProvider"])


def embed(texts):
    encoded = tokenizer.encode_batch(texts)
    inputs = {key: np.asarray([getattr(e,attr) for e in encoded],dtype=np.int64)
              for key,attr in zip(("input_ids","attention_mask","token_type_ids"),
                                  ("ids","attention_mask","type_ids"))}
    vectors = model.run(None,inputs)[0][:,0,:]
    return (vectors / np.linalg.norm(vectors,axis=1,keepdims=True)).tolist()


def connect(path):
    client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection("enterprise", metadata={"hnsw:space":"cosine"}, embedding_function=None)


def search(db, question, scope):
    if not db.count():
        return []
    vector = embed(["为这个句子生成表示以用于检索相关文章："+question])
    result = db.query(query_embeddings=vector,n_results=min(15,db.count()),
                      where={"file":scope} if scope else None)
    words = set(re.findall(r"(?=([\u4e00-\u9fff]{2}))",question))
    words.update(re.findall("[a-zA-Z0-9]+",question.lower()))
    hits = []
    for body,meta,distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        coverage = sum(w in body.lower() for w in words)/max(len(words),1)
        similarity = 1-distance
        score = similarity + .22*coverage
        if similarity >= .58 or (coverage > 0 and similarity >= .42):
            hits.append(dict(**meta,text=body,score=round(score,4)))
    hits.sort(key=lambda h:h["score"],reverse=True)
    return [h for h in hits[:3] if h["score"] >= hits[0]["score"]-.105]

