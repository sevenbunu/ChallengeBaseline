"""Проверка протокола без сетевых запросов."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import httpx
import submit


class ClientTests(unittest.TestCase):
    def test_limit_and_feedback(self):
        requests = []

        def handler(request):
            requests.append(request.url.path)
            if request.url.path.endswith("/finish"):
                self.assertEqual(json.loads(request.content), {"answer": "42"})
                return httpx.Response(200, json={"success": True})
            if request.url.path.endswith("/next"):
                return httpx.Response(200, json={
                    "done": False, "instruction": "Test", "tools": [],
                    "task_id": "task-001", "session_id": "private",
                })
            return httpx.Response(200, json={"submitted_at": None})

        agent = Mock()
        agent.solve.return_value = "42"
        output = io.StringIO()
        with (
            httpx.Client(transport=httpx.MockTransport(handler), base_url="https://test.invalid") as client,
            patch.object(submit, "build_agent", return_value=agent),
            patch.object(submit, "make_tools", return_value=[]),
            redirect_stdout(output),
        ):
            submit.run(client, "local-id", None, limit=1)
        agent.feedback.assert_called_once_with(True)
        self.assertEqual(requests, ["/runs/local-id", "/runs/local-id/next", "/sessions/private/finish"])
        self.assertEqual(output.getvalue(), "task-001: решена\nПрогон сохранён.\n")

    def test_completion(self):
        def handler(request):
            return httpx.Response(200, json={"done": True, "submitted_at": None})

        with (
            httpx.Client(transport=httpx.MockTransport(handler), base_url="https://test.invalid") as client,
            patch.object(submit, "submit") as finish,
        ):
            submit.run(client, "local-id", None)
            finish.assert_called_once_with(client, "local-id")
