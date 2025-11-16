import express from "express";
import cors from "cors";
import fetch from "node-fetch";

const app = express();
app.use(cors());
app.use(express.json());

const XTTS_URL = "http://127.0.0.1:5003/tts";

app.post("/api/tts", async (req, res) => {
  try {
    const { text, language = "es", speaker = null } = req.body || {};

    if (!text || !text.trim()) {
      return res.status(400).json({ error: "Texto vacío" });
    }

    const response = await fetch(XTTS_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, language, speaker }),
    });

    if (!response.ok) {
      const errorText = await response.text().catch(() => "");
      return res
        .status(500)
        .json({ error: "Error en XTTS", detail: errorText });
    }

    // Proxy de stream binario
    res.setHeader("Content-Type", "audio/wav");
    res.setHeader("Content-Disposition", 'inline; filename="tts.wav"');

    response.body.pipe(res);
  } catch (err) {
    console.error("Error /api/tts:", err);
    res.status(500).json({ error: "Error interno de servidor" });
  }
});

const PORT = 4000;
app.listen(PORT, () => {
  console.log(`Servidor Node TTS escuchando en http://localhost:${PORT}`);
});
