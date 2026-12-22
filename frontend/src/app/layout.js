import "./globals.css";

export const metadata = {
  title: "PDF Keyword Search",
  description:
    "Fast, deterministic keyword-only PDF search powered by PostgreSQL Full-Text Search.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
