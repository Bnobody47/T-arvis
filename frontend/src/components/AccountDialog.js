import { useState } from "react";
import { api } from "../lib/api";
import Banner from "./Banner";
import Dialog from "./Dialog";

export default function AccountDialog({ user, onClose }) {
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [result, setResult] = useState(null);

  const submit = async (event) => {
    event.preventDefault();
    try {
      await api.changePassword(current, next);
      setCurrent("");
      setNext("");
      setResult({ kind: "success", text: "Password changed. Your other devices were signed out." });
    } catch (e) {
      setResult({ kind: "error", text: e.message });
    }
  };

  return (
    <Dialog title="Your account" onClose={onClose}>
      <p className="doc-details">
        Signed in as {user.username} ({user.role}), workspace “{user.workspace}”
      </p>
      <form className="stack" onSubmit={submit}>
        <Banner kind={result?.kind}>{result?.text}</Banner>
        <label className="field">
          Current password
          <input type="password" value={current} onChange={(e) => setCurrent(e.target.value)} autoComplete="current-password" required />
        </label>
        <label className="field">
          New password (at least 10 characters)
          <input type="password" value={next} onChange={(e) => setNext(e.target.value)} autoComplete="new-password" minLength={10} required />
        </label>
        <button type="submit" className="btn-primary">Change password</button>
      </form>
    </Dialog>
  );
}
