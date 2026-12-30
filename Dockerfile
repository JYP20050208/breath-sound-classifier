# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_INDEX_URL=${PIP_INDEX_URL}

WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --retries 10 --timeout 120 -r requirements.txt gunicorn

# CPU 版 torch wheel 约 220MB，pip 单连接中断后只能重下；
# 这里用 Range 断点续传 + 缓存挂载，构建失败重跑时已下载部分不会丢
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/tmp/torch-wheels \
    python - <<'PY'
import os, re, subprocess, sys, time, urllib.request, zipfile

BASE = "https://download.pytorch.org"
CACHE = "/tmp/torch-wheels"
os.makedirs(CACHE, exist_ok=True)

html = urllib.request.urlopen(BASE + "/whl/cpu/torch/", timeout=60).read().decode("utf-8", "ignore")
urls = set(re.findall(r'href="(https://[^"]*?/whl/cpu/torch-[0-9.]+(?:%2B|\+)cpu-cp312-cp312-manylinux[^"#]*x86_64\.whl)', html))
if not urls:
    sys.exit("torch wheel not found in CPU index")
url = max(urls, key=lambda u: tuple(int(x) for x in re.search(r"torch-([0-9.]+)", u).group(1).split(".")))
path = os.path.join(CACHE, os.path.basename(url).replace("%2B", "+"))


def complete(p):
    try:
        with zipfile.ZipFile(p) as z:
            return z.testzip() is None
    except Exception:
        return False


if not complete(path):
    for attempt in range(1, 41):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=60) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                with open(path, mode) as f:
                    while True:
                        chunk = r.read(1 << 16)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
            if complete(path):
                print(f"torch wheel ready: {os.path.basename(path)} ({have / 1e6:.1f} MB)", flush=True)
                break
        except Exception as e:
            print(f"torch download interrupted ({attempt}): {e}", flush=True)
            time.sleep(3)
    else:
        sys.exit("torch download failed after 40 attempts")

subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--retries", "10", "--timeout", "120", path])
PY

COPY app.py train.py predict.py streamlit_app.py ./
COPY core ./core
COPY deep ./deep
COPY knowledge ./knowledge
COPY model ./model

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/var/uploads \
    && chown -R appuser /app
USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4)" || exit 1

CMD ["gunicorn", "-w", "2", "-k", "gthread", "--threads", "4", "-b", "0.0.0.0:5000", \
     "--access-logfile", "-", "--error-logfile", "-", "app:create_app()"]
