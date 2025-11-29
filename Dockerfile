FROM python:3.12-slim

WORKDIR /app
COPY . /app

RUN mkdir -p /app/.files /app/.chainlit && \
    touch /app/chainlit.md && \
    chmod -R 777 /app/.files /app/.chainlit

ENV CHAINLIT_UI=True
ENV CHAINLIT_BROWSER_AUTO_OPEN=false

# Single install step only
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

EXPOSE 7860
ENV PORT=7860
CMD ["sh", "-c", "echo \"Using PORT=${PORT}\" && chainlit run app.py --host 0.0.0.0 --port ${PORT}"]
