import { useState } from "react";
import { api } from "../lib/api";
import Banner from "./Banner";

export default function LoginForm({ onSignedIn }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (event) => {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      await api.login(username, password);
      await onSignedIn();
    } catch (e) {
      setError(e.message);
      setBusy(false);
    }
  };

  return (
    <main className="login-page">
      <form className="panel login-card" onSubmit={submit}>
        <div className="brand-mark" aria-hidden="true">T</div>
        <h1 className="state-title">Sign in to T-arvis</h1>
        <Banner>{error}</Banner>
        <label className="field">
          Username
          <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" autoFocus required />
        </label>
        <label className="field">
          Password
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" required />
        </label>
        <button type="submit" className="btn-primary" disabled={busy}>
          {busy ? "Signing in…" : "Sign in"}
        </button>
        <p className="composer-hint">No account? Ask your T-arvis admin to add you.</p>
      </form>
    </main>
  );
}
