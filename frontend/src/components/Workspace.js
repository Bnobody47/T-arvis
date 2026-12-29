import { useEffect, useState } from "react";
import { useChat } from "../hooks/useChat";
import { useDocuments } from "../hooks/useDocuments";
import { api } from "../lib/api";
import AccountDialog from "./AccountDialog";
import ChatPanel from "./ChatPanel";
import ChatsPanel from "./ChatsPanel";
import DocumentsPanel from "./DocumentsPanel";
import { SidebarIcon } from "./Icons";
import UsersDialog from "./UsersDialog";

export default function Workspace({ user, aiEnabled, onSignOut }) {
  // On a phone the chat comes first; the button in the header opens the documents.
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth > 920);
  const [tab, setTab] = useState("docs");
  const [dialog, setDialog] = useState(null);
  const [selectedId, setSelectedId] = useState(null);
  const [useAi, setUseAi] = useState(aiEnabled);
  const [ai, setAi] = useState(null);
  const maxFileSizeMb = ai?.max_file_size_mb ?? 25;
  const library = useDocuments(maxFileSizeMb);
  const chat = useChat({ documentId: selectedId, setDocumentId: setSelectedId, useAi });

  useEffect(() => {
    // Optional details; the page works without them.
    api.aiStatus().then(setAi).catch(() => {});
  }, []);

  const tabButton = (id, label, count) => (
    <button type="button" role="tab" aria-selected={tab === id} className={`sidebar-tab${tab === id ? " is-active" : ""}`} onClick={() => setTab(id)}>
      {label}<span className="tab-count">{count}</span>
    </button>
  );
  const sidebarLabel = sidebarOpen ? "Hide sidebar" : "Show sidebar";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <button type="button" className="icon-btn sidebar-toggle-btn" title={sidebarLabel} aria-label={sidebarLabel} onClick={() => setSidebarOpen(!sidebarOpen)}>
              <SidebarIcon />
            </button>
            <div className="brand-mark" aria-hidden="true">T</div>
            <div>
              <h1 className="brand-title">T-arvis</h1>
              <p className="brand-subtitle">Ask your documents</p>
            </div>
          </div>
          {user.auth_enabled && (
            <nav className="topbar-badges" aria-label="Account">
              {user.role === "admin" && <button type="button" className="btn-xs" onClick={() => setDialog("users")}>People</button>}
              <button type="button" className="btn-xs" onClick={() => setDialog("account")}>{user.username}</button>
              <button type="button" className="btn-xs" onClick={onSignOut}>Sign out</button>
            </nav>
          )}
        </div>
      </header>

      <main className={`workspace${sidebarOpen ? "" : " sidebar-collapsed"}`}>
        {sidebarOpen && (
          <aside className="panel sidebar-panel" aria-label="Documents and chats">
            <div className="sidebar-tabs" role="tablist">
              {tabButton("docs", "Documents", library.documents.length)}
              {tabButton("chats", "Chats", chat.conversations.length)}
            </div>
            {tab === "docs" ? (
              <DocumentsPanel library={library} selectedId={selectedId} onSelect={setSelectedId} maxFileSizeMb={maxFileSizeMb} hybrid={Boolean(ai?.hybrid_search)} />
            ) : (
              <ChatsPanel chat={chat} />
            )}
          </aside>
        )}
        <ChatPanel
          chat={chat}
          documents={library.documents}
          selectedId={selectedId}
          onSelect={setSelectedId}
          aiEnabled={aiEnabled}
          useAi={useAi}
          setUseAi={setUseAi}
          notice={ai?.ollama?.error}
          noDocuments={!library.loading && library.documents.length === 0}
        />
      </main>
      {dialog === "users" && <UsersDialog me={user} onClose={() => setDialog(null)} />}
      {dialog === "account" && <AccountDialog user={user} onClose={() => setDialog(null)} />}
    </div>
  );
}
