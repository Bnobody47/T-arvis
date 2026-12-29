import "./globals.css";

export const metadata = {
  title: "T-arvis",
  description: "Ask questions about your documents in English and Amharic.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
