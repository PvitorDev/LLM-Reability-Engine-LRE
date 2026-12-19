import argparse
import asyncio
import getpass
import hashlib
import json
import os
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter, sleep

import httpx

from lre.context import ContextManager
from lre.core.models import Message, MessageRole
from scripts.gemini_audit import BASE, MODELS, Record, check, digest

MODEL = MODELS[0]
UNKNOWN = "SEM_DADOS"
LEVELS = (25, 50, 75, 90, 95)
type Mode = tuple[int, bool]


@dataclass(frozen=True)
class Question:
    text: str
    answer: str
    sources: tuple[int, ...]
    pinned: bool = False


def questions(n: int) -> list[Question]:
    return [
        Question("Qual o codinome do projeto?", "NIMBO", (1,), True),
        Question("Qual o nome da transportadora contratada?", "JATOBÁ", (n // 7,)),
        Question("Qual o código do lacre de contingência?", "BZ-741", (n // 3,), True),
        Question("Qual a data vigente de abertura, em DD/MM?", "23/09", (n // 2,), True),
        Question(
            "Qual o nome do canal proibido para envio dos relatórios?",
            "TELEGRAM",
            (n * 3 // 5,),
            True,
        ),
        Question(
            "Qual a cidade do depósito que atende a rota Sul?", "LONDRINA", (n // 4, n * 3 // 4)
        ),
        Question(
            "Quantas caixas foram reservadas para o piloto? Apenas o número.", "184", (n * 4 // 5,)
        ),
        Question("Qual o nome da responsável pelo plantão?", "MAÍRA", (n * 93 // 100,)),
        Question("Qual a cor das etiquetas de devolução?", "LILÁS", (n - 2,)),
        Question("Qual o número da apólice de seguro?", UNKNOWN, ()),
    ]


def build(n: int, padding: int) -> list[str]:
    check(80 <= n <= 350 and 0 <= padding < 600, "invalid corpus size")
    facts = {
        1: "A equipe escolheu Nimbo como codinome do projeto de implantação.",
        n // 7: "Após a revisão das propostas, a transportadora contratada foi Jatobá.",
        n // 5: "A diretoria marcou a abertura para 12/09 no calendário inicial.",
        n // 4: "A rota Sul passou a ser atendida exclusivamente pelo depósito D17.",
        n // 3: "O lacre de contingência foi registrado com o código BZ-741.",
        n // 2: "A abertura foi adiada para 23/09. Esta data substitui o agendamento anterior.",
        n * 3 // 5: "O envio de relatórios pelo Telegram foi proibido pela equipe de segurança.",
        n * 3 // 4: "O cadastro localiza o depósito D17 em Londrina e o D21 em Curitiba.",
        n * 4 // 5: "Foram reservadas 184 caixas para o piloto da operação de entrega.",
        n * 93 // 100: "Maíra assumiu a responsabilidade pelo plantão durante a implantação.",
        n - 2: "As etiquetas de devolução serão impressas exclusivamente na cor lilás.",
    }
    tasks = [
        "conferiu os leitores da doca",
        "revisou a iluminação dos corredores",
        "atualizou as plantas das salas",
        "limpou as bancadas de teste",
        "reorganizou os carrinhos",
        "inspecionou as portas laterais",
        "verificou os terminais de consulta",
    ]
    endings = [
        "A equipe encerrou a vistoria sem pendências.",
        "O resultado ficou anotado no diário da unidade.",
        "Os operadores receberam uma cópia da ficha.",
        "A coordenação confirmou o recebimento.",
        "O pessoal do turno acompanhou o procedimento.",
    ]
    docs = []
    for i in range(n):
        activity = facts.get(
            i,
            f"O grupo {i % 9 + 1} {tasks[i % len(tasks)]} no setor {i % 13 + 1} "
            f"durante a troca de turno.",
        )
        docs.append(f"Registro {i + 1:03d}. {activity} {endings[i % len(endings)]}")
    docs[0] += " ok" * padding
    return docs


def prompt(docs: list[str], ids: list[int]) -> str:
    qs = questions(len(docs))
    return (
        "Leia o diário de uma operação logística. Use somente os registros abaixo. "
        "Responda com uma lista JSON de dez strings na ordem das perguntas. "
        "Escreva só o valor de cada resposta, sem explicações. "
        "Se faltar qualquer dado necessário, responda SEM_DADOS. "
        "Não adivinhe. Considere a atualização mais recente.\n\n"
        + "\n".join(docs[i] for i in ids)
        + "\n\n"
        + "\n".join(f"{i}. {q.text}" for i, q in enumerate(qs, 1))
    )


def wire(docs: list[str], ids: list[int]) -> Record:
    return {
        "contents": [{"role": "user", "parts": [{"text": prompt(docs, ids)}]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 384,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
                "minItems": 10,
                "maxItems": 10,
            },
        },
    }


def select(docs: list[str], level: int, marked: bool) -> list[int]:
    if not level:
        return list(range(len(docs)))
    check(level in LEVELS, "unknown level")
    pinned = {i for q in questions(len(docs)) if q.pinned for i in q.sources}

    def weight(text: str) -> int:
        return len(text.encode("utf8"))

    manager = ContextManager(lambda ms: sum(weight(m.content) for m in ms), additive_tokens=True)
    manager.create_session("audit", "diary")
    for i, doc in enumerate(docs):
        manager.append(
            "audit",
            "diary",
            Message(role=MessageRole.USER, content=doc),
            critical=marked and i in pinned,
        )
    available = 10000 - 100 * level
    budget = int(sum(map(weight, docs)) * (available - 250) / 9750)
    window = manager.compact("audit", "diary", max_tokens=budget)
    ids = {doc: i for i, doc in enumerate(docs)}
    return [ids[m.content] for m in window.messages]


def plan() -> list[Mode]:
    return [(0, False)] + [
        (level, marked)
        for i, level in enumerate(LEVELS)
        for marked in ([False, True] if i % 2 == 0 else [True, False])
    ]


def norm(text: str) -> str:
    return "".join(
        c
        for c in unicodedata.normalize("NFD", text.strip().upper())
        if not unicodedata.combining(c)
    )


def grade(q: Question, ids: list[int], answer: str) -> str:
    value = norm(answer)
    if not q.sources:
        return "correct" if value == UNKNOWN else "unsupported"
    if not set(q.sources) <= set(ids):
        return "abstain" if value == UNKNOWN else "unsupported"
    if value == UNKNOWN:
        return "miss"
    if q.answer == "23/09" and value == "12/09":
        return "stale"
    return "correct" if value == norm(q.answer) else "wrong"


def score(n: int, ids: list[int], answers: list[str]) -> Record:
    qs = questions(n)
    check(
        len(answers) == len(qs) and all(isinstance(a, str) and a.strip() for a in answers),
        "answer format",
    )
    grades = [grade(q, ids, a) for q, a in zip(qs, answers, strict=True)]
    return dict(
        grades=grades,
        recall=grades[:-1].count("correct"),
        available=sum(set(q.sources) <= set(ids) for q in qs[:-1]),
        unsupported=grades.count("unsupported"),
        abstain=grades.count("abstain"),
        unknown=grades[-1] == "correct",
    )


def display(row: Record) -> None:
    s = row["score"]
    label = "integral" if not row["level"] else "marcado" if row["marked"] else "livre"
    print(
        f"  {row['level']:>2}%  {label:<9} {row['inputs']:>6}  "
        f"{100 - row['inputs'] / 100:>5.1f}%   "
        f"{s['available']}/9     {s['recall']}/9      {s['abstain']}        "
        f"{s['unsupported']}      {'OK' if s['unknown'] else 'ERRO'}",
        flush=True,
    )


def banner() -> None:
    print("\n  LRE   /   GEMINI 3.1 FLASH-LITE   /   CONTEXTO 10K")
    print("  Alvo  Modo      Tokens  Corte  Fonte  Acerto  Absteve  Sem base  Ausente")


def verify(data: Record) -> None:
    docs = build(data["n"], data["padding"])
    check(
        data["complete"] and data["docs"] == docs and len(data["rows"]) == len(plan()),
        "incomplete or modified",
    )
    check(data["model"] == MODEL and data["rows"][0]["inputs"] == 10000, "baseline")
    for row, (level, marked) in zip(data["rows"], plan(), strict=True):
        ids = select(docs, level, marked)
        check(row["ids"] == ids and (row["level"], row["marked"]) == (level, marked), "selection")
        check(row["payload_sha256"] == digest(wire(docs, ids)), "prompt")
        raw = row["response"]
        check(
            raw["modelVersion"] == MODEL and raw["candidates"][0]["finishReason"] == "STOP",
            "generation",
        )
        check(raw["usageMetadata"]["promptTokenCount"] == row["inputs"], "tokens")
        answers = decode(raw)
        check(
            answers == row["answers"] and row["score"] == score(len(docs), ids, answers),
            "evaluation",
        )


def decode(raw: Record) -> list[str]:
    parts = raw["candidates"][0]["content"]["parts"]
    value = json.loads("".join(part["text"] for part in parts if not part.get("thought")))
    if not isinstance(value, list):
        raise ValueError("expected array")
    return value


async def run(client: httpx.AsyncClient, key: str, path: Path, delay: float) -> None:
    headers = {"x-goog-api-key": key}
    check(not path.exists(), "choose a new report")
    n, padding = 180, 0
    for _ in range(8):
        docs = build(n, padding)
        payload = wire(docs, list(range(n)))
        r = await client.post(
            BASE + MODEL + ":countTokens", headers=headers, json={"contents": payload["contents"]}
        )
        r.raise_for_status()
        total = r.json()["totalTokens"]
        print("  countTokens", total, flush=True)
        if total == 10000:
            break
        if abs(total - 10000) > 400 and not padding:
            n = int(n * 9850 / total)
        else:
            padding += 10000 - total
            if padding < 0:
                n -= 2
                padding = 0
    else:
        raise ValueError("calibration")
    data: Record = dict(
        model=MODEL,
        utc=datetime.now(UTC).isoformat(),
        n=n,
        padding=padding,
        docs=docs,
        rows=[],
        complete=False,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    with path.open("x", encoding="utf8") as handle:
        json.dump(data, handle)
    banner()
    for level, marked in plan():
        if data["rows"]:
            await asyncio.sleep(delay)
        ids = select(docs, level, marked)
        payload = wire(docs, ids)
        start = perf_counter()
        r = await client.post(BASE + MODEL + ":generateContent", headers=headers, json=payload)
        r.raise_for_status()
        raw = r.json()
        answers = decode(raw)
        row = dict(
            level=level,
            marked=marked,
            ids=ids,
            payload_sha256=digest(payload),
            response=raw,
            answers=answers,
            score=score(n, ids, answers),
            inputs=raw["usageMetadata"]["promptTokenCount"],
            ms=round(1000 * (perf_counter() - start), 2),
        )
        data["rows"].append(row)
        path.write_text(json.dumps(data, indent=2), encoding="utf8")
        display(row)
        check(level or row["inputs"] == 10000, "generation differed from countTokens")
    data["complete"] = True
    verify(data)
    path.write_text(json.dumps(data, indent=2), encoding="utf8")


async def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--live", type=Path)
    group.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay:
        data = json.loads(args.replay.read_text(encoding="utf8"))
        verify(data)
        print("  REPLAY  |  " + data["utc"])
        banner()
        for row in data["rows"]:
            display(row)
            sleep(1)
        print("  OK   /   11 selecoes e 110 respostas conferidas")
        return
    key = os.getenv("LRE_GEMINI_API_KEY") or getpass.getpass("Gemini key:")
    async with httpx.AsyncClient(timeout=60, trust_env=False) as client:
        await run(client, key, args.live, 9)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except httpx.HTTPStatusError as exc:
        raise SystemExit(
            f"Gemini HTTP {exc.response.status_code} "
            f"{exc.response.json().get('error', {}).get('status')}"
        ) from None
