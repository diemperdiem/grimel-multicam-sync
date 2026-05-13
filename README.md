# grimel-multicam-sync

Sincronización temporal de videos multi-cámara mediante cross-correlation
de audio. Pensado para casos donde herramientas comerciales fallan por
audio saturado o de baja calidad.

> Estado: WIP. Semana 1 de desarrollo: prueba de concepto con 2 videos.

## Problema

Grabar el mismo evento con varias cámaras de celular produce N pistas
de video con offsets temporales arbitrarios. Sincronizarlas a mano toma
horas. DaVinci Resolve y otras herramientas comerciales se basan en
detectar transientes claros en el audio, lo que falla cuando:

- Los micrófonos de celular están saturados (música electrónica alta,
  conciertos, escenarios industriales).
- El audio comparte energía espectral entre canales pero no transientes
  limpios.

## Enfoque

Cross-correlation sobre la señal de audio completa, no sobre transientes
detectados. La correlación cruzada encuentra el desfase temporal que
maximiza la similitud entre dos señales, aún cuando ambas estén
distorsionadas, siempre que compartan estructura temporal.

Pipeline:

1. Extraer pista de audio de cada video con `ffmpeg` (mono, 44.1 kHz).
2. Cargar las señales como mono float32 normalizado.
3. Correr `scipy.signal.correlate` en modo `full` con backend FFT.
4. Reportar el lag que maximiza la correlación, convertido a segundos.

## Requisitos

- Python 3.11+
- `ffmpeg` en el PATH del sistema.
- `numpy`, `scipy` (ver `requirements.txt` o `pyproject.toml`).

## Instalación

```bash
git clone https://github.com/diemperdiem/grimel-multicam-sync.git
cd grimel-multicam-sync
python -m venv .venv
# Windows:    .venv\Scripts\activate
# Linux/Mac:  source .venv/bin/activate
pip install -e ".[dev]"
```

## Uso (semana 1)

```bash
python -m multicam_sync sync video1.mp4 video2.mp4
```

Salida:

```
Offset detected: video2.mp4 is 3.247s AHEAD of video1.mp4
```

`AHEAD` significa que `video2` empezó antes en tiempo real, así que su
contenido aparece adelantado respecto a `video1`. `BEHIND` es lo opuesto.

Flag `-v` imprime diagnósticos del peak de correlación.

## Tests

```bash
pytest
```

Los tests usan señales sintéticas — no requieren videos reales ni `ffmpeg`.

## Roadmap

- [x] MVP: detección de offset entre 2 videos.
- [ ] Soporte N videos.
- [ ] Preprocessing para audio saturado (filtro pasa-bajos, onset
      detection en bandas low).
- [ ] Output de videos recortados o JSON de offsets para edición externa.
- [ ] Benchmarks contra sync manual sobre dataset real de sesiones GRIMEL.

## Stack

Python, numpy, scipy, ffmpeg.

## Licencia

MIT.
