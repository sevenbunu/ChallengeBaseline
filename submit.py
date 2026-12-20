"""Клиент World Challenge на основе протокола ChallengeBaseline."""

import argparse
import json
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

from agent import build_agent

RUN_FILE = Path(".run.json")
OPENAI_URL = "https://api.openai.com/v1"


def make_tools(client, task):
    from langchain_core.tools import StructuredTool

    def wrap(spec):
        def call(**arguments):
            response = client.post(
                f"/sessions/{task['session_id']}/call",
                json={"app": spec["app"], "api": spec["api"], "arguments": arguments},
            )
            if response.status_code == 409 and response.json().get("detail") == (
                "Tool budget exhausted; finish the task"
            ):
                return "Лимит инструментов исчерпан. Дай итоговый ответ."
            return response.raise_for_status().json()["result"]

        return StructuredTool.from_function(
            func=call,
            name=spec["name"],
            description=spec["description"],
            args_schema=spec["parameters"],
        )

    return [wrap(spec) for spec in task["tools"]]


def next_task(client, run_id):
    for attempt in range(13):
        response = client.post(f"/runs/{run_id}/next")
        if response.status_code != 429 or attempt == 12:
            return response.raise_for_status().json()
        time.sleep(5)


def submit(client, run_id):
    client.post(f"/runs/{run_id}/submit").raise_for_status()
    print("Прогон сдан.")


def run(client, run_id, model, limit=None):
    state = client.get(f"/runs/{run_id}").raise_for_status().json()
    if state.get("submitted_at"):
        print("Прогон уже сдан.")
        return
    completed = 0
    while limit is None or completed < limit:
        task = next_task(client, run_id)
        if task["done"]:
            submit(client, run_id)
            return
        agent = build_agent(model, make_tools(client, task))
        answer = agent.solve(task["instruction"]).strip()
        if not answer:
            raise SystemExit("Пустой ответ. Отправка остановлена.")
        score = client.post(
            f"/sessions/{task['session_id']}/finish", json={"answer": answer}
        ).raise_for_status().json()
        agent.feedback(score["success"])
        completed += 1
        status = "решена" if score["success"] else "не решена"
        print(f"{task['task_id']}: {status}", flush=True)
    print("Прогон сохранён.")


def make_model():
    from langchain_openai import ChatOpenAI

    url = (os.getenv("LLM_BASE_URL") or OPENAI_URL).rstrip("/")
    official = url == OPENAI_URL
    name = os.getenv("LLM_MODEL") or ("gpt-6-luna" if official else None)
    key = os.getenv("LLM_API_KEY") or (os.getenv("OPENAI_API_KEY") if official else "local")
    if not name or not key:
        raise SystemExit("Проверьте модель и ключ в .env.")
    return ChatOpenAI(
        model=name, base_url=url, api_key=key, timeout=120, max_retries=0,
        max_completion_tokens=512 if official and name == "gpt-6-luna" else None,
    )


def main():
    from openai import OpenAIError

    parser = argparse.ArgumentParser(description="Запуск агента World Challenge")
    parser.add_argument("--limit", type=int, help="Сколько задач обработать")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--new", action="store_true", help="Начать новый прогон")
    mode.add_argument("--submit", action="store_true", help="Сдать текущий прогон досрочно")
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.submit):
        parser.error("Нужен положительный --limit без --submit.")

    load_dotenv()
    url = os.getenv("CHALLENGE_URL", "").rstrip("/")
    key = os.getenv("CHALLENGE_KEY")
    if not url or not key:
        parser.error("Укажите CHALLENGE_URL и CHALLENGE_KEY.")
    run_id = None
    if RUN_FILE.exists() and not args.new:
        saved = json.loads(RUN_FILE.read_text(encoding="utf-8"))
        if saved["url"] != url:
            parser.error("Сохранённый прогон относится к другому серверу.")
        run_id = saved["id"]
    if args.submit and not run_id:
        parser.error("Нет сохранённого прогона.")

    try:
        with httpx.Client(
            base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=150
        ) as client:
            if args.submit:
                submit(client, run_id)
                return
            model = make_model()
            if not run_id:
                student = {"full_name": input("ФИО: ").strip(), "group": input("Группа: ").strip()}
                if not all(student.values()):
                    parser.error("Введите ФИО и группу.")
                run_id = client.post("/runs", json=student).raise_for_status().json()["id"]
                tmp = RUN_FILE.with_suffix(".tmp")
                tmp.write_text(json.dumps({"url": url, "id": run_id}), encoding="utf-8")
                tmp.replace(RUN_FILE)
            run(client, run_id, model, args.limit)
    except httpx.HTTPStatusError as exc:
        parser.exit(1, f"Сервер соревнования вернул HTTP {exc.response.status_code}.\n")
    except (httpx.RequestError, OpenAIError) as exc:
        parser.exit(1, f"Ошибка подключения или модели ({type(exc).__name__}).\n")


if __name__ == "__main__":
    main()
