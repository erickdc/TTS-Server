# f5_server.py
import io
import socket
import sys

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# === CONFIG ===
F5_HOST = "127.0.0.1"   # donde corre socket_server.py
F5_PORT = 9999          # mismo puerto que uses en socket_server.py
SAMPLE_RATE = 24000     # debe coincidir con sampling_rate del modelo


class TTSRequest(BaseModel):
    text: str


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def generate_audio_f5(text: str) -> np.ndarray:
    """
    Cliente síncrono al socket de F5-TTS.
    Recibe audio float32 y devuelve un array numpy 1D.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("Texto vacío")

    try:
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_socket.connect((F5_HOST, F5_PORT))
    except OSError as e:
        raise RuntimeError(f"No se pudo conectar a F5-TTS en {F5_HOST}:{F5_PORT}: {e}")

    try:
        # Enviar texto en UTF-8
        client_socket.sendall(text.encode("utf-8"))

        buffer = b""
        while True:
            chunk = client_socket.recv(4096)
            if not chunk:
                # fin de conexión
                break

            # El servidor marca el final con "END_OF_AUDIO"
            if b"END_OF_AUDIO" in chunk:
                buffer += chunk.replace(b"END_OF_AUDIO", b"")
                break

            buffer += chunk

        if not buffer:
            raise RuntimeError("F5-TTS devolvió audio vacío (buffer=0 bytes)")

        # Bytes -> float32
        if len(buffer) % 4 != 0:
            # Algo raro en el stream
            raise RuntimeError(
                f"El tamaño del buffer ({len(buffer)} bytes) "
                "no es múltiplo de 4; audio corrupto."
            )

        audio_array = np.frombuffer(buffer, dtype=np.float32).copy()

        if audio_array.size == 0:
            raise RuntimeError("Array de audio vacío después de decodificar.")

        # Log rápido para debug
        print(
            f"[F5] Audio recibido: {audio_array.size} muestras, "
            f"min={audio_array.min():.4f}, max={audio_array.max():.4f}",
            file=sys.stderr,
        )

        # Si la amplitud es MUY baja, normalizamos un poco
        peak = float(np.max(np.abs(audio_array)))
        if peak < 1e-4:
            print("[F5] Advertencia: audio casi silencio (peak muy bajo).", file=sys.stderr)
        elif peak > 0:
            audio_array = audio_array / peak * 0.95

        return audio_array

    finally:
        client_socket.close()


@app.post("/tts")
def tts_endpoint(payload: TTSRequest):
    """
    Endpoint HTTP:
      POST /tts { "text": "..." } -> WAV mono 24kHz PCM16
    """
    try:
        audio = generate_audio_f5(payload.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Convertir float32 -> WAV (PCM16) en memoria
    wav_io = io.BytesIO()
    # soundfile convierte automáticamente de float32 a PCM16
    sf.write(wav_io, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    wav_io.seek(0)

    return StreamingResponse(
        wav_io,
        media_type="audio/wav",
        headers={"Content-Disposition": 'inline; filename="f5_tts.wav"'},
    )


@app.get("/health")
def health():
    return {"ok": True, "host": F5_HOST, "port": F5_PORT}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "f5_server:app",
        host="0.0.0.0",
        port=5003,
        reload=False,
    )
