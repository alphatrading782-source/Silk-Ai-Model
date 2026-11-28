from silk.store import SQLiteStore


def test_task_and_event_persistence(tmp_path):
    path = tmp_path / "state.sqlite3"
    store = SQLiteStore(path)
    task_id = store.create_task("Persist this task")
    store.set_status(task_id, "running", increment_iterations=True)
    store.add_event(task_id, "test_event", {"ok": True})

    reopened = SQLiteStore(path)
    task = reopened.get_task(task_id)
    assert task is not None
    assert task["goal"] == "Persist this task"
    assert task["iterations"] == 1
    assert reopened.get_events(task_id)[-1]["payload"] == {"ok": True}
