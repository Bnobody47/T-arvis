import { PlusIcon, TrashIcon } from "./Icons";

export default function ChatsPanel({ chat }) {
  return (
    <div className="doc-section">
      <button type="button" className="new-chat-btn" onClick={chat.startNew} disabled={chat.sending}>
        <PlusIcon />
        <span>New chat</span>
      </button>
      {chat.conversations.length === 0 ? (
        <div className="empty-sidebar">
          <strong>No saved chats yet</strong>
          Ask a question to start your first conversation.
        </div>
      ) : (
        <ul className="doc-list">
          {chat.conversations.map((conv) => (
            <li key={conv.id} className={`doc-item chat-history-item${conv.id === chat.activeId ? " is-selected" : ""}`}>
              <div className="doc-item-row">
                <button type="button" className="doc-meta-btn" disabled={chat.sending} onClick={() => chat.open(conv.id)}>
                  <p className="doc-name" title={conv.title}>{conv.title}</p>
                  <p className="doc-details">
                    {conv.message_count} {conv.message_count === 1 ? "message" : "messages"}
                  </p>
                </button>
                <button type="button" className="icon-btn" title="Delete chat" aria-label={`Delete chat ${conv.title}`} disabled={chat.sending} onClick={() => chat.remove(conv.id)}>
                  <TrashIcon />
                </button>
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
