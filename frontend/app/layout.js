import Link from "next/link";
import "./globals.css";

export const metadata = {
  title: {
    default: "FirstAid Voice — First aid, by voice",
    template: "%s · FirstAid Voice",
  },
  description:
    "Voice-first first aid guidance for low-internet areas in India. First aid guidance only — not a doctor. For emergencies, call 108 or 112.",
};

export const viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#103d33",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>
        <div className="site-shell">
          <header className="site-header">
            <Link href="/" className="brand" aria-label="FirstAid Voice home">
              <span className="brand-mark" aria-hidden="true">
                <span className="brand-dot" />
              </span>
              <span className="brand-text">
                <span className="brand-name">FirstAid Voice</span>
                <span className="brand-sub">First aid, by voice</span>
              </span>
            </Link>
            <nav className="site-nav" aria-label="Primary">
              <Link href="/" className="nav-link">
                Keypad
              </Link>
              <Link href="/dashboard" className="nav-link">
                Dashboard
              </Link>
              <span className="phase-pill">Phase 4 · Grounded guidance</span>
            </nav>
          </header>

          {children}

          <footer className="site-footer">
            <p>
              <strong>First aid guidance only — not a doctor.</strong> In an emergency, call{" "}
              <a href="tel:108">108</a> (ambulance) or <a href="tel:112">112</a> (all
              emergencies).
            </p>
            <p className="footer-meta">
              Phase 4 preview · No audio is stored · Free and open-source tools only
            </p>
          </footer>
        </div>
      </body>
    </html>
  );
}
