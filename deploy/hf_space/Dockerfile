FROM python:3.11-slim

# git is only needed to fetch the app code from GitHub at build time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs the container as user ID 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR $HOME/app

# App code comes from GitHub (public repo). Change GIT_REF to pin a branch, tag or commit.
ARG GIT_REF=main
RUN git clone https://github.com/gredss/responsible-ai-toolkit.git . \
    && git checkout "$GIT_REF"

# CPU-only torch keeps the image small; the rest comes from the repo's requirement files.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt -r requirements-live.txt

# Tab 5 downloads <model>/<Domain>/best_model.pt from this Hub repo on demand.
ENV DASHBOARD_HF_REPO=Gredss/indobert-clickbait-models

EXPOSE 7860
CMD ["streamlit", "run", "src/dashboard_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
