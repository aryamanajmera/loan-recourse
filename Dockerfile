# The web API as a container: Python 3.12, the pinned packages, the code and the four saved models.
#
#   docker build -t loan-recourse-api .
#   docker run --rm -p 10000:10000 loan-recourse-api      then open http://localhost:10000/docs
FROM python:3.12-slim

# Log lines appear as they are written
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# The packages first, so a change to the code does not install them again. pip warns against
# installing as root on a computer someone uses. In an image that is the normal way.
COPY requirements-api.txt .
RUN pip install --no-cache-dir --root-user-action=ignore -r requirements-api.txt

COPY api/ api/
COPY src/ src/
COPY models/ models/

# Compile the project's code now. The service runs as a user who cannot write here, so it could
# not keep the compiled files itself and would compile again at every start.
RUN python -m compileall -q api src

# The files keep the permissions they had on the machine that built the image. Let every user
# read them, so the service can load its own code wherever the image was built.
RUN chmod -R a+rX /app

# Run as a user who can change nothing in the image
RUN useradd --no-create-home --uid 10001 service
USER service

# Render sets PORT and expects the service to listen on it. 10000 is Render's default.
ENV PORT=10000
EXPOSE 10000

# exec hands the process over to the server, so a stop signal reaches it
CMD ["sh", "-c", "exec python -m uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
