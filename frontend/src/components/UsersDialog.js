import { useCallback, useEffect, useState } from "react";
import { api } from "../lib/api";
import Banner from "./Banner";
import Dialog from "./Dialog";

const EMPTY = { username: "", password: "", role: "member", workspace: "" };

export default function UsersDialog({ me, onClose }) {
  const [users, setUsers] = useState([]);
  const [draft, setDraft] = useState({ ...EMPTY, workspace: me.workspace });
  const [message, setMessage] = useState(null);

  const run = useCallback(async (action, success) => {
    try {
      await action();
      setUsers((await api.users()).users);
      setMessage(success ? { kind: "success", text: success } : null);
      return true;
    } catch (e) {
      setMessage({ kind: "error", text: e.message });
      return false;
    }
  }, []);

  useEffect(() => {
    run(async () => {});
  }, [run]);

  const add = async (event) => {
    event.preventDefault();
    if (await run(() => api.createUser(draft), `Added ${draft.username}.`)) {
      setDraft({ ...EMPTY, workspace: draft.workspace });
    }
  };
  const set = (key) => (event) => setDraft({ ...draft, [key]: event.target.value });

  return (
    <Dialog title="People" onClose={onClose} wide>
      <Banner kind={message?.kind} onDismiss={() => setMessage(null)}>{message?.text}</Banner>
      <div className="md-table-wrap">
        <table className="md-table">
          <thead>
            <tr><th>Name</th><th>Workspace</th><th>Role</th><th>Access</th></tr>
          </thead>
          <tbody>
            {users.map((user) => (
              <tr key={user.id}>
                <td>{user.username}</td>
                <td>{user.workspace}</td>
                <td>
                  <select
                    className="scope-select"
                    aria-label={`Role of ${user.username}`}
                    value={user.role}
                    onChange={(e) => run(() => api.updateUser(user.id, { role: e.target.value }))}
                  >
                    <option value="member">Member</option>
                    <option value="admin">Admin</option>
                  </select>
                </td>
                <td>
                  <button
                    type="button"
                    className={`btn-xs${user.is_active ? " danger" : ""}`}
                    aria-label={`${user.is_active ? "Disable" : "Enable"} ${user.username}`}
                    onClick={() => run(() => api.updateUser(user.id, { is_active: !user.is_active }))}
                  >
                    {user.is_active ? "Disable" : "Enable"}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <form className="user-form" onSubmit={add}>
        <label className="field">Username<input value={draft.username} onChange={set("username")} minLength={2} autoComplete="off" required /></label>
        <label className="field">First password<input type="password" value={draft.password} onChange={set("password")} minLength={10} autoComplete="new-password" required /></label>
        <label className="field">Workspace<input value={draft.workspace} onChange={set("workspace")} required /></label>
        <label className="field">
          Role
          <select value={draft.role} onChange={set("role")}>
            <option value="member">Member</option>
            <option value="admin">Admin</option>
          </select>
        </label>
        <button type="submit" className="btn-primary">Add person</button>
      </form>
      <p className="composer-hint">People in the same workspace share documents. Chats are always private.</p>
    </Dialog>
  );
}
