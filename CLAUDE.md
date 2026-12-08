# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Contexto

Repositorio de un equipo del **Costa Rica Big Data School 2026** (CeNAT / CNCA, 7–11 de diciembre de 2026),
un taller de cinco días sobre IA generativa. Los módulos se construyen en este orden: tokenizador →
grafo de conocimiento → embeddings y búsqueda semántica → red neuronal pequeña → atención → extracción
con LLM y enriquecimiento del grafo → RAG. El jueves el equipo elige el proyecto final (**chatbot o
motor de predicción**) sobre un conjunto de datos real del equipo. El viernes se presenta.

El trabajo corre en el clúster compartido **Kabré** (CNCA), con trabajos Slurm. Los datos, los modelos
y los índices viven en el espacio del proyecto en el clúster, no en el repo.

## Estado actual

El repo todavía no tiene código: solo `README.md`, `LICENSE` (MIT) y `CONTRIBUTING.md`. Todavía no hay
comandos de build, lint ni pruebas. Cuando se agreguen `requirements.txt`, `src/`, `notebooks/` o
scripts de Slurm, hay que actualizar este archivo con los comandos reales.

## Flujo de Git (detalle en CONTRIBUTING.md)

- Nunca hacer commit directo en `main` ni en `develop`. Las ramas `feature/`, `fix/`, `docs/` y `chore/` salen de `develop`.
- No se usan pull requests. Cada rama se integra en local a `develop` con `git merge --no-ff` y luego se borra. `develop` pasa a `main` al cierre de cada día, también con `--no-ff` y con la etiqueta `v0.N-diaN`.
- El viernes a las 12:00 se congela `main` con `v1.0-final`. Después de eso solo entran ramas `fix/` críticas.
- Commits en inglés con Conventional Commits: `tipo(alcance): descripción` (en imperativo y minúscula, sin punto final, ≤ 72 caracteres). Alcances: `tokenizer`, `embeddings`, `nn`, `attention`, `graph`, `search`, `extraction`, `rag`, `eval`, `app`, `slurm`, `data`.
- Nunca usar `git push --force` en ramas compartidas. Para deshacer una integración, usar `git revert -m 1`.

## Convenciones del código

- La lógica reutilizable va en módulos `.py` bajo `src/` y la exploración va en `notebooks/`. Si dos personas necesitan el mismo notebook, la lógica compartida se pasa a `src/`.
- Los notebooks se suben sin salidas (`nbstripout`).
- No se versionan datos (salvo muestras < 1 MB en `data/sample/`), pesos (`*.pt`, `*.bin`, `*.safetensors`, `*.ckpt`), embeddings ni índices precalculados, salidas `slurm-*.out` ni `.env`.
- Python con `ruff check . && ruff format .`. Las semillas se fijan en los experimentos. Las dependencias nuevas se agregan a `requirements.txt` en la misma rama.
