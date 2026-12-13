"""API 第二道拒答回归：检索过关但 LLM 判定法条不足时，reason 与历史记录必须一致。"""

from unittest import mock

from fastapi.testclient import TestClient

from api.main import app

CHUNK = {
    "text": "第五百八十五条 当事人可以约定一方违约时应当根据违约情况向对方支付一定数额的违约金。",
    "law": "民法典",
    "article": "第五百八十五条",
    "score": 0.9,
    "norm": "当事人可以约定违约金",
}


def test_insufficient_answer_returns_reason_and_is_logged_as_refused():
    retrieval = {"chunks": [CHUNK], "confidence": 0.9, "note": "hybrid+rerank"}
    answer = {"answer": "知识库未覆盖", "insufficient": True, "citations": []}

    with (
        mock.patch("api.main.retrieve", return_value=retrieval),
        mock.patch("api.main.answer_question", return_value=answer),
        mock.patch("api.main.db.save_history", return_value="hid-test") as save,
    ):
        with TestClient(app) as client:
            # 账号体系常驻：先登录拿管理员 token，否则 401
            login = client.post("/api/auth/login",
                                json={"username": "admin", "password": "admin123"})
            assert login.status_code == 200
            token = login.json()["token"]
            resp = client.post("/api/ask", json={"question": "合同违约金如何计算"},
                               headers={"X-Auth-Token": token})

    assert resp.status_code == 200
    data = resp.json()
    assert data["refused"] is True
    assert "参考法条不足" in data["reason"]
    assert save.call_args.args[2] is True  # save_history 的 refused 位
