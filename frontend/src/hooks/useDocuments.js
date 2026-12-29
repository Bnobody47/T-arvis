import { useCallback, useEffect, useState } from "react";
import { api } from "../lib/api";

const WORKING = new Set(["queued", "processing", "indexing"]);
const EXTENSIONS = [".pdf", ".docx", ".doc"];

/** The document list. Refreshes by itself while the server is still working on something. */
export function useDocuments(maxFileSizeMb) {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [uploadLabel, setUploadLabel] = useState("");

  const refresh = useCallback(async () => {
    try {
      setDocuments((await api.documents()).documents);
      return true;
    } catch (e) {
      setError(e.message);
      return false;
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const isWorking = documents.some((d) => WORKING.has(d.index_status));
  useEffect(() => {
    if (!isWorking) return undefined;
    const timer = setInterval(refresh, 2000);
    return () => clearInterval(timer);
  }, [isWorking, refresh]);

  const upload = async (fileList) => {
    const files = Array.from(fileList || []);
    if (files.length === 0 || uploadLabel) return;
    setError("");
    setNotice("");
    const problems = [];
    let added = 0;
    for (const [index, file] of files.entries()) {
      setUploadLabel(files.length > 1 ? `${index + 1} of ${files.length}: ${file.name}` : file.name);
      const name = file.name.toLowerCase();
      if (!EXTENSIONS.some((ext) => name.endsWith(ext))) {
        problems.push(`${file.name}: use a PDF or Word file.`);
      } else if (file.size > maxFileSizeMb * 1024 * 1024) {
        problems.push(`${file.name}: larger than ${maxFileSizeMb} MB.`);
      } else {
        try {
          await api.upload(file);
          added += 1;
        } catch (e) {
          problems.push(`${file.name}: ${e.message}`);
        }
      }
    }
    setUploadLabel("");
    if (problems.length) setError(problems.join(" "));
    if (added) setNotice(added === 1 ? "File added. Reading it now." : `${added} files added. Reading them now.`);
    await refresh();
  };

  /** Runs an action, shows its error if it fails, and refreshes the list. */
  const act = async (action) => {
    setError("");
    setNotice("");
    try {
      await action();
      return true;
    } catch (e) {
      setError(e.message);
      return false;
    } finally {
      await refresh();
    }
  };

  return {
    documents,
    loading,
    error,
    notice,
    uploadLabel,
    upload,
    clearError: () => setError(""),
    clearNotice: () => setNotice(""),
    remove: (id) => act(() => api.deleteDocument(id)),
    reprocess: (id) => act(() => api.reprocess(id)),
    finishIndexing: () => act(api.finishIndexing),
  };
}
