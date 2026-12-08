# Cómo contribuir

Guía de trabajo en equipo para el repositorio del **Costa Rica Big Data School 2026**
(CeNAT / CNCA, 7–11 de diciembre de 2026). Durante la semana el equipo construye
tokenizador, embeddings, grafo de conocimiento, búsqueda semántica y RAG, y termina
con un **proyecto final** (chatbot o motor de predicción) que se presenta el viernes.

El flujo es un Git Flow simplificado: lo bastante estricto para que `main` siempre
funcione en la presentación, y lo bastante ligero para una semana de trabajo.

---

## 1. Ramas

| Rama | Para qué | Quién escribe |
|------|----------|---------------|
| `main` | Versión estable y demostrable. Lo que se presenta el viernes. | Solo por merge desde `develop`. |
| `develop` | Integración diaria del trabajo del equipo. | Solo por merge desde ramas de trabajo. |
| `feature/<tema>` | Funcionalidad nueva (`feature/tokenizador-bpe`, `feature/rag-retriever`). | Una persona o pareja. |
| `fix/<tema>` | Corrección de un error (`fix/embeddings-dim`). | Quien lo encontró. |
| `docs/<tema>` | Documentación, notebooks explicativos, presentación. | Cualquiera. |
| `chore/<tema>` | Configuración, dependencias, scripts de Slurm, limpieza. | Cualquiera. |

Reglas:

1. **Nunca se hace commit directo en `main` ni en `develop`.**
2. Toda rama nace de `develop` actualizado.
3. Nombres en minúscula, con guiones y cortos: `feature/grafo-neo4j`, no `Feature/Mi_Rama_Nueva`.
4. Una rama = un tema. Si se desvía, se abre otra.
5. Las ramas viven poco (horas, máximo un día). Al integrarse se eliminan.

### Configuración inicial (una sola vez)

Quien administra el repo crea `develop`:

```bash
git switch main && git pull
git switch -c develop
git push -u origin develop
```

No se usan pull requests: las ramas se integran en local con `git merge --no-ff`
(sección 2). En GitHub (*Settings → Branches*) se puede proteger `main` y `develop`
contra `push --force` y contra el borrado, sin exigir pull request.

---

## 2. Ciclo de trabajo

```bash
# 1. Partir de develop actualizado
git switch develop
git pull

# 2. Crear la rama de trabajo
git switch -c feature/tokenizador-bpe

# 3. Trabajar y hacer commits pequeños
git add src/tokenizer.py
git commit -m "feat(tokenizer): add byte-pair merge loop"

# 4. Antes de integrar, traer lo último de develop a tu rama
git fetch origin
git merge origin/develop        # resolver conflictos aquí, en tu rama

# 5. Integrar a develop con merge commit (sin pull request)
git switch develop && git pull
git merge --no-ff feature/tokenizador-bpe
git push origin develop

# 6. Borrar la rama, en local y en GitHub si la subiste
git branch -d feature/tokenizador-bpe
git push origin --delete feature/tokenizador-bpe
```

El `--no-ff` crea siempre el merge commit, así cada tema queda agrupado en el
historial y se puede revertir de una vez. Avisen al equipo cuando integren.

---

## 3. Mensajes de commit

Se usa [Conventional Commits](https://www.conventionalcommits.org/) **en inglés**:

```
tipo(alcance): descripción corta en imperativo
```

- Minúscula, sin punto final, máximo 72 caracteres.
- Tipos: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `perf`.
- Alcances sugeridos según los módulos de la semana: `tokenizer`, `embeddings`,
  `nn`, `attention`, `graph`, `search`, `extraction`, `rag`, `eval`, `app`, `slurm`, `data`.

Ejemplos:

```
feat(embeddings): add cosine similarity search over team corpus
fix(graph): deduplicate entities before inserting edges
docs(rag): explain chunking strategy in notebook
chore(slurm): add GPU job script for kabre
```

---

## 4. Integración a `develop`

- No se usan pull requests. Cada rama se integra con `git merge --no-ff` (sección 2).
- Destino: **siempre `develop`** (salvo la integración a `main`, ver sección 5).
- Antes de integrar, la rama debe pasar `ruff` y los notebooks o scripts principales
  deben correr de principio a fin. No se integra nada que los rompa.
- Ramas pequeñas: es mejor integrar tres ramas de 50 líneas que una de 600.

---

## 5. Integración a `main` y calendario de la semana

`develop` → `main` se integra con `git merge --no-ff` cuando el estado es demostrable.
Cada integración se marca con una etiqueta:

| Momento | Qué se integra a `main` | Etiqueta |
|---------|-------------------------|----------|
| Lunes, cierre | Tokenizador + primer grafo de conocimiento | `v0.1-dia1` |
| Martes, cierre | Embeddings, búsqueda semántica, modelo pequeño | `v0.2-dia2` |
| Miércoles, cierre | Extracción con LLM y grafo enriquecido | `v0.3-dia3` |
| Jueves, cierre | Sistema integrado (RAG) + base del proyecto final | `v0.4-dia4` |
| **Viernes, 12:00** | **Congelamiento**: versión que se presenta | `v1.0-final` |

```bash
git switch main && git pull
git merge --no-ff origin/develop
git tag -a v0.1-dia1 -m "Day 1: tokenizer and knowledge graph"
git push origin main --tags
```

**Congelamiento del viernes:** desde las 12:00 (preparación de presentaciones) no
entra código nuevo a `main`. Solo se aceptan ramas `fix/` críticas, revisadas por
el equipo, para que la demo no falle.

---

## 6. Qué NO se sube al repositorio

El trabajo corre en un sistema compartido (clúster **Kabré**), así que hay que
cuidar lo que se versiona:

- **Datos** del equipo (crudos o procesados), salvo muestras pequeñas (< 1 MB) en `data/sample/`.
- **Modelos y pesos** (`*.pt`, `*.bin`, `*.safetensors`, `*.ckpt`), embeddings precalculados, índices vectoriales.
- **Credenciales**: `.env`, tokens de API, llaves SSH, usuarios del clúster.
- Salidas de Slurm (`slurm-*.out`, `*.err`) y logs.
- Entornos virtuales, `__pycache__/`, `.ipynb_checkpoints/`.

Los datos y modelos se guardan en el espacio del proyecto en Kabré y el código
documenta en el README la ruta donde están.

### Notebooks

Los notebooks generan conflictos difíciles de resolver. Para evitarlo:

- Limpiar las salidas antes de hacer commit (*Kernel → Restart & Clear Output*), o instalar
  [`nbstripout`](https://github.com/kynan/nbstripout): `pip install nbstripout && nbstripout --install`.
- Una persona por notebook a la vez. Si dos personas necesitan el mismo, la lógica
  compartida se pasa a un módulo `.py` y se importa.

---

## 7. Código Python

- Python con estilo PEP 8; se recomienda pasar [`ruff`](https://docs.astral.sh/ruff/)
  antes del commit: `ruff check . && ruff format .`
- Funciones reutilizables en módulos (`src/`), exploración en notebooks (`notebooks/`).
- Fijar semillas aleatorias en experimentos para que los resultados sean reproducibles.
- Las dependencias nuevas se agregan a `requirements.txt` en la misma rama que las usa.

---

## 8. Conflictos y problemas

- Los conflictos se resuelven **en la rama de trabajo**, nunca en `develop` ni `main`.
- Si una integración rompe `develop`, se revierte con `git revert -m 1 <commit-del-merge>`
  y se corrige en una rama `fix/`. **No usar `git push --force`** en ramas compartidas.
- ¿Dudas? Se pregunta al equipo o al staff del taller antes de forzar algo.
