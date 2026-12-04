FROM python:3.12-bookworm

RUN useradd --create-home --uid 1000 app
USER app
WORKDIR /home/app
COPY --chown=app:app requirements.txt train.py recommender.py ./
COPY --chown=app:app scripts/ scripts/
RUN bash scripts/build.sh
COPY --chown=app:app api.py ./
ENV PORT=7860
EXPOSE 7860
CMD ["bash", "scripts/serve.sh"]
