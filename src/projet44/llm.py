"""Accès au LLM avec sortie structurée (Pydantic) et nouvelles tentatives automatiques."""
import time
from functools import lru_cache
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from . import config

T = TypeVar("T", bound=BaseModel)


def llm_enabled() -> bool:
    return config.LLM_BACKEND == "ollama"


@lru_cache(maxsize=1)
def get_chat_model():
    from langchain_ollama import ChatOllama
    return ChatOllama(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0,
        num_predict=config.LLM_MAX_TOKENS,            # longueur maximale de la réponse (évite les réponses sans fin)
        num_ctx=4096,                                 # taille du contexte (prompt + réponse)
        client_kwargs={"timeout": config.LLM_TIMEOUT},  # abandon d'un appel trop long (secondes)
    )


def ask_structured(system: str, user: str, schema: Type[T], retries: int = 1) -> Optional[T]:
    """Pose une question au LLM et renvoie un objet `schema` validé, ou None après échec.

    with_structured_output demande au modèle de répondre en JSON conforme au schéma ;
    Pydantic valide la réponse. En cas d'erreur (JSON invalide, délai dépassé), on réessaie.
    """
    if not llm_enabled():
        return None
    model = get_chat_model().with_structured_output(schema)
    messages = [("system", system), ("human", user)]
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            res = model.invoke(messages)
            if config.VERBOSE:
                print(f"      [LLM] {schema.__name__:12s} OK en {time.time() - t0:5.1f} s", flush=True)
            return res
        except Exception as exc:  # réponse mal formée, délai dépassé…
            if config.VERBOSE:
                print(f"      [LLM] {schema.__name__:12s} ÉCHEC en {time.time() - t0:5.1f} s "
                      f"({type(exc).__name__}), essai {attempt + 1}/{retries + 1}", flush=True)
            messages.append(("human", f"Ta réponse précédente était invalide ({type(exc).__name__}). "
                                      "Réponds uniquement avec un JSON conforme au schéma."))
    return None
