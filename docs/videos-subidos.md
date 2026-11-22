# Videos subidos: de sin entrenar a entrenados

Qué pasa con un video que alguien sube a la app, cómo entra al entrenamiento y cómo se borra si la persona lo pide. Todo lo de esta guía vive en carpetas ignoradas por Git: los videos nunca van al repositorio.

## Dónde queda cada cosa

| Qué | Dónde |
|---|---|
| Video sin entrenar, tal como llegó, con el consentimiento | `data/uploads/untrained/<job>/up<job>.<ext>` y `consent.json` (versión del texto y cuándo se aceptó) |
| Video que ya pasó por un entrenamiento | `data/uploads/trained/<job>/`: lo mismo, más `cuts.csv` (qué clips salieron de él) |
| Registro de cada video | `data/uploads/log.md`: un renglón por evento |
| Cuadros clave y cámara lenta que vio la persona | `$(getconf DARWIN_USER_TEMP_DIR)servelab-*/<job>/`: temporales, macOS los borra con el tiempo |

`<job>` es el código al azar que la app le da a cada video (12 letras y números). No dice quién es la persona.

La app escribe en `log.md` el evento `subido`: la fecha (UTC), el nombre original del archivo, el tamaño y la versión del consentimiento. Si el video es idéntico, byte por byte, a uno ya guardado en `data/uploads/` o a uno de `data/raw/` o `data/demo/`, la app lo analiza igual pero no lo guarda, y escribe `repetido` con el nombre del video al que es igual. Quien sigue esta guía agrega los demás eventos a mano, al final de la tabla:

| evento | cuándo |
|---|---|
| `entrenado` | sus clips entraron a un modelo nuevo |
| `sin usar` | se revisó y no tenía un saque que sirva (va a `trained/` igual, para que `untrained/` solo tenga pendientes) |
| `borrado` | la persona pidió borrarlo |

## Entrenar con los videos sin entrenar

Cuando toque ("usa los videos sin entrenar y entrena el modelo"), para cada carpeta de `data/uploads/untrained/`:

1. **Revisa el consentimiento.** Si falta `consent.json`, no uses ese video.
2. **Corta un clip por saque**, igual que una sesión de práctica (README, *Evaluation*, paso 1). `find` busca los saques. Revisa la imagen `data/processed/split/up<job>.jpg`, y luego `cut` escribe los clips en `data/raw/up<job>-s01.mp4`, `-s02`… con `cuts.csv` junto al video:

   ```bash
   uv run python -m strokes.serve.split find data/uploads/untrained/*/up*
   uv run python -m strokes.serve.split cut data/uploads/untrained/<job>/up<job>.mov --name up<job> [--drop 2] [--add 3.1]
   ```

   Si `find` no encuentra ningún saque, el video no sirve. Muévelo a `trained/` (paso 9) con el evento `sin usar`.

   Una copia comprimida de otro video (por ejemplo, reenviada por chat) no es idéntica byte por byte, así que la app la guarda. Para encontrarlas, compara el movimiento de las muñecas de cada video con el de los demás subidos y con `data/processed/pose/`. Usa solo el de mejor calidad y marca los otros `sin usar` con "copia de `<job>`".
3. **Puntos del cuerpo** de cada clip. Revisa la imagen: MediaPipe puede seguir a otra persona.

   ```bash
   uv run python -m core.pose data/raw/up<job>-s*.mp4 --sheet
   ```

4. **Agrega a la persona** en `data/annotations/players.csv`. El ID es `up<job>`. Mano: la que se ve en el video. Nivel: el que vean los dos. `consent_recording` es `yes` y `consent_image` es `no`, porque el texto que aceptó promete no publicar el video ni sus cuadros. En `notes` va algo como "Aceptó el consentimiento 2026-11-21 de la app el 2026-11-22T02:11:46Z (data/uploads)".
5. **Etiquetas.** Las pone Claude, a pedido del equipo, como con `p01`. Mira los cuadros de cada clip y escribe su renglón directo en `eval/serve/labels.csv` (guía en `data/README.md`), con `notes` que empiecen con `claude: labeled by Claude at the team's request on <fecha>` y digan qué se ve. Así la evaluación puede separar esas etiquetas de las del equipo. Un clip que no se puede juzgar lleva `valid` 0: también le sirve al gate. Antes de mirar los cuadros, revisa que el consentimiento del video cubra que los vea una IA. Si no lo cubre, los etiquetan los dos miembros con la herramienta:

   ```bash
   uv run python -m eval.label      # http://127.0.0.1:7861, lista solo los clips nuevos
   uv run python -m eval.run_eval --agreement eval/serve/labels_ernesto.csv eval/serve/labels_hugo.csv
   ```

6. **Datos.** La primera vez, agrega `"up"` a `NEW` en `strokes/serve/dataset.py`. Así los videos subidos quedan aparte, como `jc-post` o `pro04`: no cambian los modelos ya reportados, y solo entran al entrenamiento cuando se piden con `--more`.

   ```bash
   uv run python -m strokes.serve.dataset
   ```

7. **Modelo nuevo**, con la misma receta que M1e más los videos subidos. Usa el siguiente nombre libre (`m1h`, `m1i`…) y agrégalo a `MODELS` en `eval/value.py` y `eval/bias.py`: la app toma el umbral del modelo de `value.csv`. Compáralo con M1e en los videos de prueba, que nunca cambian:

   ```bash
   uv run python -m strokes.serve.train --heights --epochs 85 --more up --name m1h
   uv run python -m eval.value
   uv run python -m eval.bias
   uv run python -m strokes.serve.gate     # el gate entrena con todo lo etiquetado menos la prueba: ya los incluye
   ```

   Si el modelo nuevo no es peor que M1e en prueba, ponlo en la app: `model: m1h` en `configs/default.yaml`. Si es peor, la app se queda con M1e. Los clips igual cuentan como usados, porque el gate ya los aprendió.
8. **Pruebas y commit**: `uv run pytest`, y un commit con etiquetas, `players.csv`, `dataset.py`, `configs/` y `experiments/serve/`. Ningún video ni `data/` entra al commit.
9. **Mueve cada video y regístralo:**

   ```bash
   mkdir -p data/uploads/trained && mv data/uploads/untrained/<job> data/uploads/trained/
   ```

   En `log.md`: `| <fecha UTC> | <job> | entrenado | m1h (commit abc1234), clips up<job>-s01 a s03 |`, o `sin usar` con el motivo.

## Borrar un video si la persona lo pide

La persona escribe al correo del consentimiento con el día y la hora en que subió el video.

1. **Encuentra el video** en `log.md`. Las fechas están en UTC: Guatemala es UTC−6, así que las 8:11 p. m. del 21 de noviembre son `2026-11-22T02:11` UTC. Si hay varios candidatos, pide otro dato antes de borrar: el nombre del archivo o el tamaño.
2. **Si sigue en `untrained/`**, borra su carpeta y sus temporales:

   ```bash
   rm -r data/uploads/untrained/<job>
   rm -rf "$(getconf DARWIN_USER_TEMP_DIR)"servelab-*/<job>
   ```

3. **Si ya está en `trained/`**, borra también todo lo que salió de él, y rehaz los datos para que ningún entrenamiento futuro lo use:

   ```bash
   rm -r data/uploads/trained/<job>
   rm -rf "$(getconf DARWIN_USER_TEMP_DIR)"servelab-*/<job>
   rm -f data/raw/up<job>-s*.mp4 data/processed/pose/up<job>-s*.* data/processed/split/up<job>.*
   for f in eval/serve/labels.csv eval/serve/labels_ernesto.csv eval/serve/labels_hugo.csv data/annotations/players.csv; do
     grep -v "^up<job>" "$f" > "$f.tmp" && mv "$f.tmp" "$f"
   done
   uv run python -m strokes.serve.dataset
   ```

   Haz commit de las etiquetas y de `players.csv` sin esos renglones. El modelo que ya está en la app lo aprendió y lo sigue sabiendo hasta el próximo entrenamiento. El consentimiento promete que los modelos que se entrenen después no lo usan. Si la persona lo pide, entrena otra vez ahora (paso 7 de la sección anterior).
4. **Regístralo** en `log.md`: `| <fecha UTC> | <job> | borrado | pedido por correo; clips, etiquetas y datos borrados |`. Contéstale a la persona que ya se borró.

En Git quedan, en commits viejos, renglones de etiquetas con el código `up<job>`. No son el video ni una imagen, y el código ya no apunta a nada.
