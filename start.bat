@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 py -3.11 -m venv .venv || goto fail
)
if not exist .venv\ready (
 .venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple || goto fail
 echo ok>.venv\ready
)
echo Open http://127.0.0.1:8765
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8765
:fail
pause
