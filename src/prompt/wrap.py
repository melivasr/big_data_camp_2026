"""Etapa 1 (Wrap): envolver la conversación en un prompt con marcadores de rol.

Challenge 1 del martes ("What Happens When You Hit Enter"). La aplicación arma
el texto que recibe el modelo: la instrucción de sistema, los turnos previos y
la pregunta nueva, cada uno marcado con su rol, y termina con ``[ASSISTANT]``,
que es donde el modelo empieza a generar.

Uso::

    python -m src.prompt.wrap
"""

Turno = tuple[str, str]
"""Un turno del historial: ``(rol, texto)``."""


def build_prompt(system: str, history: list[Turno], user: str) -> str:
    """Construye el prompt envuelto con marcadores de rol, una línea por turno.

    Args:
        system: Instrucción de sistema; va en la primera línea como ``[SYSTEM]``.
        history: Turnos previos como pares ``(rol, texto)``; el rol se escribe en
            mayúsculas, por ejemplo ``("user", "Hola")`` da ``[USER] Hola``.
        user: Pregunta nueva del usuario; va como la última línea ``[USER]``.

    Returns:
        El prompt completo, con líneas separadas por ``\\n`` y terminado en una
        línea ``[ASSISTANT]`` sola, sin espacio al final.
    """
    lines: list[str] = [f"[SYSTEM] {system}"]
    lines += [f"[{role.upper()}] {text}" for role, text in history]
    lines += [f"[USER] {user}", "[ASSISTANT]"]
    return "\n".join(lines)


# Variables iniciales del challenge.
system: str = "Answer briefly."
history: list[Turno] = [
    ("USER", "Topic?"),
    ("ASSISTANT", "Volcanoes make ash."),
]
user: str = "What do volcanoes make?"

prompt: str = build_prompt(system, history, user)

if __name__ == "__main__":
    print(prompt)
