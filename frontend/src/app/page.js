"use client";

import { useCallback, useEffect, useState } from "react";
import LoginForm from "../components/LoginForm";
import Workspace from "../components/Workspace";
import { api, setSignedOutHandler } from "../lib/api";

/** Decides between loading, sign-in and the app itself. */
export default function HomePage() {
  const [state, setState] = useState({ view: "loading" });

  const load = useCallback(async () => {
    try {
      const health = await api.health();
      const { user } = await api.me();
      setState({ view: "app", user, aiEnabled: health.mode === "ai" });
    } catch (e) {
      setState(e.status === 401 ? { view: "login" } : { view: "offline", message: e.message });
    }
  }, []);

  useEffect(() => {
    setSignedOutHandler(() => setState({ view: "login" }));
    load();
  }, [load]);

  const signOut = async () => {
    try {
      await api.logout();
      window.history.replaceState(null, "", window.location.pathname);
      setState({ view: "login" });
    } catch (e) {
      setState({ view: "offline", message: e.message });
    }
  };

  if (state.view === "app") {
    return <Workspace key={state.user.id} user={state.user} aiEnabled={state.aiEnabled} onSignOut={signOut} />;
  }
  if (state.view === "login") return <LoginForm onSignedIn={load} />;
  return (
    <main className="login-page">
      <div className="panel login-card" role="status">
        {state.view === "loading" ? (
          <span className="spinner" aria-label="Loading" />
        ) : (
          <>
            <p>{state.message}</p>
            <button type="button" className="btn-primary" onClick={load}>Try again</button>
          </>
        )}
      </div>
    </main>
  );
}
