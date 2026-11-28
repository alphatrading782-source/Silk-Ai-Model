from silk.store import SQLiteStore


def test_task_and_note_persistence(tmp_path):
    path = tmp_path / "silk.sqlite3"
    store = SQLiteStore(path)
    task_id = store.create_task("remember this task")
    store.write_note("greeting", "hello")
    assert store.get_task(task_id)["goal"] == "remember this task"
    assert store.read_note("greeting") == "hello"
    reopened = SQLiteStore(path)
    assert reopened.read_note("greeting") == "hello"
    assert reopened.get_messages(task_id)[0]["content"] == "remember this task"
